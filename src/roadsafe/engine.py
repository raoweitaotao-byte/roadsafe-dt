"""微观交通仿真引擎。

时间推进采用**固定步长 + 整数微秒时钟**：
每一步的物理时间严格等于 `steps * dt_us`，不使用 `t += dt` 的浮点累加，
因此长时间仿真不会出现时钟漂移——这是"可复现"的前提。

单步流程（顺序不可随意调换）：

    1. 重建车道索引（每车道按路程降序，得到前车关系）
    2. 边界发车（受入口净距约束，避免"凭空生成"）
    3. 换道决策（MOBIL 简化版，概率触发 + 双车道安全间隙）
    4. 安全评价（TTC / DRAC / 风险 / 几何碰撞）
    5. 半隐式欧拉积分（先更新速度，再更新位置）
    6. 边界驶离（s 超过路段长度即离场）
    7. 时钟推进
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .car_following import clamp_accel, idm_accel, lane_change_decision
from .config import SimConfig
from .core import SimClock
from .network import Road, build_corridor
from .safety import SafetyMonitor
from .vehicle import VEHICLE_TYPES, Vehicle

TYPE_ID = {"car": 0, "truck": 1, "ebike": 2}
LAT_SPEED = 1.0  # 换道横向速度（米/秒）

COLUMNS = [
    "t", "vid", "type", "lane", "s", "x", "y",
    "v", "a", "gap", "rel_v", "ttc", "drac", "risk", "lat",
]


class Simulation:
    """双向多车道微观交通仿真。"""

    def __init__(self, cfg: SimConfig, road: Optional[Road] = None) -> None:
        cfg.validate()
        self.cfg = cfg
        self.road = road or build_corridor(
            length=cfg.road_length,
            lanes_per_direction=cfg.lanes_per_direction,
            lane_width=cfg.lane_width,
            speed_limit=cfg.speed_limit,
        )
        self.rng = random.Random(cfg.seed)
        self.clock = SimClock(cfg.dt)
        self.vehicles: List[Vehicle] = []
        self._by_id: Dict[int, Vehicle] = {}
        self._next_id = 0
        self.monitor = SafetyMonitor(
            ttc_threshold=cfg.ttc_threshold,
            drac_threshold=cfg.drac_threshold,
            collision_tol=cfg.collision_tol,
        )
        self._lane_sorted: Dict[int, List[Vehicle]] = {}
        self._leader: Dict[int, Optional[Vehicle]] = {}
        self.frames: List[List[float]] = []

        # 施工区：封闭每个方向最内侧的一条车道，制造强制换道与冲突
        n = cfg.lanes_per_direction
        self.closed_lanes = {0, n} if cfg.workzone else set()
        self.wz_start = cfg.workzone_start

        self.n_exited = 0
        self.n_spawned = 0
        self._speed_integral = 0.0
        self._speed_samples = 0
        self._risk_sum = 0.0
        self._risk_count = 0

        self._prefill()

    # ------------------------------------------------------------ 初始化
    def _prefill(self) -> None:
        """在路网上预置一批车辆，避免仿真开始时路面空荡。"""
        for lane in self.road.lanes:
            if lane.index in self.closed_lanes:
                continue
            s = self.rng.uniform(25.0, 55.0)
            while s < lane.length - 30.0:
                self._add_vehicle(lane.index, s)
                s += self.rng.uniform(34.0, 64.0)

    def _choose(self, lane_index: int) -> tuple:
        """按比例抽样车型；非机动车只能落在最外侧车道。

        返回 (车型, 实际车道)。
        """
        r = self.rng.random()
        if r < self.cfg.car_ratio:
            vt = "car"
        elif r < self.cfg.car_ratio + self.cfg.truck_ratio:
            vt = "truck"
        else:
            vt = "ebike"
        if vt == "ebike" and not self.road.is_slow_lane(lane_index):
            slow = [i for i in self.road.same_direction(lane_index) if self.road.is_slow_lane(i)]
            if slow:
                lane_index = self.rng.choice(slow)
            else:
                vt = "car"
        return vt, lane_index

    def _place_ok(self, lane_index: int, s: float, length: float) -> bool:
        for other in self.vehicles:
            if other.lane != lane_index:
                continue
            if abs(other.s - s) < (other.length + length) / 2.0 + 6.0:
                return False
        return True

    def _add_vehicle(self, lane_index: int, s: float, vtype: Optional[str] = None) -> Optional[Vehicle]:
        if vtype is None:
            vtype, lane_index = self._choose(lane_index)
        props = VEHICLE_TYPES[vtype]
        if not self._place_ok(lane_index, s, props.length):
            return None
        lane = self.road.lane(lane_index)
        v0 = self.rng.uniform(*props.speed_range)
        v0 = min(v0, lane.speed_limit)
        v_in = v0 * 0.9

        # 入网速度必须与前方车流相容：能在剩余间距内减到前车速度。
        # 否则会出现"15 m/s 的小汽车贴在 4 m/s 的电动自行车后面 7 m"这种
        # 初始化即注定碰撞的场景（不是模型不会刹车，而是一开始就没有刹车距离）。
        lead = None
        for other in self.vehicles:
            if other.lane == lane_index and other.s > s:
                if lead is None or other.s < lead.s:
                    lead = other
        if lead is not None:
            gap = lead.s - s - (lead.length + props.length) / 2.0
            v_safe = lead.v + math.sqrt(
                2.0 * props.max_decel * max(gap - props.min_gap, 0.0)
            )
            v_in = max(0.0, min(v_in, v_safe))

        veh = Vehicle(
            vid=self._next_id,
            vtype=vtype,
            lane=lane_index,
            s=s,
            lat=0.0,
            v=v_in,
            desired_speed=v0,
            entry_time=self.clock.t,
        )
        self._next_id += 1
        self.vehicles.append(veh)
        self._by_id[veh.vid] = veh
        self.n_spawned += 1
        return veh

    # ------------------------------------------------------------ 索引
    def _rebuild_index(self) -> None:
        self._lane_sorted = {i: [] for i in range(self.road.num_lanes)}
        for v in self.vehicles:
            self._lane_sorted[v.lane].append(v)
        self._leader = {}
        for lane_id, lst in self._lane_sorted.items():
            lst.sort(key=lambda x: x.s, reverse=True)
            for k, v in enumerate(lst):
                self._leader[v.vid] = lst[k - 1] if k > 0 else None

    def leader_of(self, v: Vehicle) -> Optional[Vehicle]:
        return self._leader.get(v.vid)

    def lane_of(self, v: Vehicle):
        return self.road.lane(v.lane)

    # ------------------------------------------------------------ 发车
    def _try_spawn(self, dt: float) -> None:
        for direction in (+1, -1):
            if self.rng.random() > dt / max(self.cfg.spawn_headway, 0.2):
                continue
            lanes = [
                i for i, ln in enumerate(self.road.lanes)
                if ln.direction == direction and i not in self.closed_lanes
            ]
            lane_index = self.rng.choice(lanes)
            lst = self._lane_sorted.get(lane_index, [])
            rear_s = lst[-1].s if lst else math.inf
            rear_len = lst[-1].length if lst else 0.0
            need = (rear_len + 5.0) / 2.0 + 8.0
            if rear_s - need > 2.0:
                self._add_vehicle(lane_index, 2.0)

    # ------------------------------------------------------------ 单步
    def _step(self) -> None:
        cfg = self.cfg
        dt = cfg.dt
        self._rebuild_index()

        self._try_spawn(dt)
        self._rebuild_index()

        # 换道
        if cfg.lane_change:
            for v in self.vehicles:
                if v.cooldown > 0:
                    v.cooldown -= dt
                    continue
                tgt = lane_change_decision(
                    v, self.road, self._lane_sorted, self.rng,
                    cfg.lane_change_cooldown, cfg.lane_change_prob, dt,
                    mandatory=(
                        v.lane in self.closed_lanes
                        and v.s > self.wz_start - cfg.workzone_warn
                    ),
                    closed_lanes=frozenset(self.closed_lanes),
                )
                if tgt is None:
                    continue
                old_y = self.road.lane(v.lane).y
                new_y = self.road.lane(tgt).y
                # 同步维护车道索引，避免同一帧内多车换到同一空档而相互重叠
                old_list = self._lane_sorted.get(v.lane, [])
                for k, o in enumerate(old_list):
                    if o is v:
                        del old_list[k]
                        break
                v.lane = tgt
                v.lat += old_y - new_y  # 保持世界坐标连续，随后平滑归零
                v.cooldown = cfg.lane_change_cooldown
                self._lane_sorted.setdefault(tgt, []).append(v)
                self._lane_sorted[tgt].sort(key=lambda x: x.s, reverse=True)

        # 换道后刷新前车关系，保证安全评价使用的是最新邻域
        self._rebuild_index()

        # 安全评价（使用当前状态）
        self.monitor.evaluate_step(
            self.clock.t, self.vehicles, self.lane_of, self.leader_of, dt
        )

        # 积分
        for v in self.vehicles:
            props = v.props
            lead = self._leader.get(v.vid)
            if lead is not None:
                gap = max(lead.s - v.s - (lead.length + v.length) / 2.0, 0.0)
                dv = v.v - lead.v
            else:
                gap, dv = math.inf, 0.0

            # 施工区封闭端视为静止障碍：没换出去的车必须在此前停下
            if v.lane in self.closed_lanes and v.s < self.wz_start:
                wall_gap = self.wz_start - v.s - v.length / 2.0
                if wall_gap < gap:
                    gap = max(wall_gap, 0.0)
                    dv = v.v

            a = idm_accel(
                v.v, v.desired_speed, gap, dv,
                props.max_accel, props.comf_decel, props.min_gap, props.headway,
            )
            v.a = clamp_accel(a, v)

            # 驾驶员分心：随机触发一次持续 0.8~2 s 的急刹，
            # 这是交通冲突的主要诱因之一，也是本仿真生成高风险样本的来源。
            if v.brake_timer > 0:
                v.brake_timer -= dt
                v.a = min(v.a, -cfg.distraction_decel)
            elif self.rng.random() < cfg.distraction_rate * dt:
                v.brake_timer = self.rng.uniform(0.8, 2.0)
            v.v = max(0.0, v.v + v.a * dt)
            v.v = min(v.v, v.desired_speed * 1.25, self.road.lane(v.lane).speed_limit * 1.3)
            v.s += v.v * dt
            v.distance += v.v * dt

            if v.lat > 1e-9:
                v.lat = max(0.0, v.lat - LAT_SPEED * dt)
            elif v.lat < -1e-9:
                v.lat = min(0.0, v.lat + LAT_SPEED * dt)

            self._speed_integral += v.v
            self._speed_samples += 1
            self._risk_sum += v.risk
            self._risk_count += 1

        # 驶离
        alive: List[Vehicle] = []
        for v in self.vehicles:
            lane = self.road.lane(v.lane)
            if v.s >= lane.length:
                v.exit_time = self.clock.t
                v.active = False
                self.n_exited += 1
                self._by_id.pop(v.vid, None)
            else:
                alive.append(v)
        self.vehicles = alive

        self.clock.tick()

    # ------------------------------------------------------------ 记录
    def _record(self) -> None:
        t = self.clock.t
        for v in self.vehicles:
            lane = self.road.lane(v.lane)
            p = lane.point(v.s, v.lat)
            self.frames.append([
                t, v.vid, TYPE_ID[v.vtype], v.lane, v.s, p.x, p.y,
                v.v, v.a,
                v.gap if math.isfinite(v.gap) else 1e4,
                v.rel_v,
                v.ttc if math.isfinite(v.ttc) else 1e4,
                v.drac, v.risk, v.lat,
            ])

    # ------------------------------------------------------------ 主循环
    def run(self, verbose: bool = False) -> dict:
        total_steps = int(round(self.cfg.duration / self.cfg.dt))
        for k in range(total_steps):
            self._step()
            if k % self.cfg.record_every == 0:
                self._record()
            if verbose and k and k % max(total_steps // 10, 1) == 0:
                print(f"  [{k / total_steps:5.1%}] t={self.clock.t:6.2f}s  "
                      f"在途 {len(self.vehicles):3d} 辆")
        return self.result()

    # ------------------------------------------------------------ 结果
    def trajectory_array(self) -> np.ndarray:
        if not self.frames:
            return np.zeros((0, len(COLUMNS)))
        return np.asarray(self.frames, dtype=np.float64)

    def result(self) -> dict:
        arr = self.trajectory_array()
        avg_speed = (
            self._speed_integral / self._speed_samples if self._speed_samples else 0.0
        )
        avg_risk = self._risk_sum / self._risk_count if self._risk_count else 0.0
        lane_km = self.cfg.road_length / 1000.0 * self.road.num_lanes
        veh_km = self.n_exited * lane_km if self.n_exited else 0.0
        conflicts = len(self.monitor.events)

        metrics = {
            "duration_s": self.cfg.duration,
            "dt_ms": self.cfg.dt * 1000.0,
            "steps": self.clock.steps,
            "vehicles_spawned": self.n_spawned,
            "vehicles_exited": self.n_exited,
            "avg_speed_mps": round(avg_speed, 4),
            "avg_speed_kmh": round(avg_speed * 3.6, 2),
            "throughput_vph": round(self.n_exited / self.cfg.duration * 3600.0, 1),
            "avg_risk": round(avg_risk, 4),
            "conflict_events": conflicts,
            "conflict_rate_per_veh_km": round(conflicts / veh_km, 3) if veh_km else 0.0,
            **self.monitor.summary(),
        }
        return {
            "config": self.cfg.to_dict(),
            "road": self.road.summary(),
            "metrics": metrics,
            "trajectory": arr,
            "conflicts": [asdict(e) for e in self.monitor.events],
        }

    # ------------------------------------------------------------ 落盘
    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        res = self.result()

        res["config"].pop("seed", None)  # 保留在独立文件中
        (out / "config.json").write_text(
            json.dumps(self.cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out / "metrics.json").write_text(
            json.dumps(res["metrics"], ensure_ascii=False, indent=2), encoding="utf-8"
        )

        np.savez_compressed(
            out / "trajectory.npz",
            data=res["trajectory"],
            columns=np.array(COLUMNS),
        )

        with (out / "conflicts.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "vid", "leader_vid", "lane", "ttc", "gap", "drac", "risk", "kind"])
            for e in res["conflicts"]:
                w.writerow([
                    f"{e['time']:.3f}", e["vid"], e["leader_vid"], e["lane"],
                    f"{e['ttc']:.4f}", f"{e['gap']:.4f}", f"{e['drac']:.4f}",
                    f"{e['risk']:.4f}", e["kind"],
                ])

        with (out / "trajectory.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            step = max(len(res["trajectory"]) // 30000, 1)
            for row in res["trajectory"][::step]:
                w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])

        return out
