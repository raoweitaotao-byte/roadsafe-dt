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
from .driver import Driver
from .intersection import (
    Crosswalk,
    PedestrianManager,
    PETMonitor,
    SignalController,
)
from .network import Road, build_corridor
from .safety import SafetyMonitor
from .vehicle import VEHICLE_TYPES, Vehicle

TYPE_ID = {"car": 0, "truck": 1, "ebike": 2}
LAT_SPEED = 1.0  # 兼容旧版换道的横向速度（米/秒）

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

        # 信号交叉口 + 行人过街
        self.intersection_enabled = bool(cfg.intersection)
        self.crosswalk = Crosswalk(cfg.intersection_x, cfg.crosswalk_width)
        self.signal = SignalController(
            cfg.signal_green, cfg.signal_yellow, cfg.signal_all_red,
            cfg.signal_walk, cfg.signal_flash,
        )
        half_width = cfg.lane_width * cfg.lanes_per_direction
        self.peds = PedestrianManager(
            self.crosswalk, cfg.pedestrian_speed, cfg.pedestrian_flow,
            road_half_width=half_width, seed=cfg.seed + 17,
        )
        self.pet = PETMonitor(cfg.pet_threshold)

        self.n_exited = 0
        self.n_spawned = 0
        self.n_lane_changes = 0
        self._speed_integral = 0.0
        self._speed_samples = 0
        self._risk_sum = 0.0
        self._risk_count = 0
        self._impaired_steps = 0
        self._driver_steps = 0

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
            driver=Driver.make(self.rng, self.cfg),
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
                if ln.direction == direction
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

        # 驾驶员状态机推进（正常 / 分心 / 疲劳）
        for v in self.vehicles:
            if v.driver is None:
                v.driver = Driver.make(self.rng, cfg)
            v.driver.update(self.rng, dt, cfg)

        # 连续换道（两自由度）：先推进进行中的换道，再处理新的换道决策
        if cfg.lane_change:
            for v in self.vehicles:
                if v.lc_active:
                    self._advance_lane_change(v, dt)
                    continue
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
                self._begin_lane_change(v, tgt)

        # 换道后刷新前车关系，保证安全评价使用的是最新邻域
        self._rebuild_index()

        # 安全评价（使用当前状态）
        self.monitor.evaluate_step(
            self.clock.t, self.vehicles, self.lane_of, self.leader_of, dt
        )

        # 积分
        self._integrate(dt)

        # 信号交叉口：行人推进 + 冲突区占用（PET）
        if self.intersection_enabled:
            t_now = self.clock.t
            self.peds.step(t_now, dt, self.signal)
            self._update_pet(t_now)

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

    # ------------------------------------------------------------ 换道轨迹
    def _begin_lane_change(self, v: Vehicle, tgt: int) -> None:
        """启动一次换道：车道归属切到目标车道，横向位移平滑过渡。"""
        cfg = self.cfg
        old_index = v.lane
        old_y = self.road.lane(old_index).y
        new_y = self.road.lane(tgt).y

        # 同步维护车道索引，避免同一帧内多车换到同一空档而相互重叠
        old_list = self._lane_sorted.get(old_index, [])
        for k, o in enumerate(old_list):
            if o is v:
                del old_list[k]
                break

        v.lane = tgt
        v.lane_from = old_index
        v.lane_to = tgt
        v.lc_offset0 = old_y - new_y
        v.lat = v.lc_offset0
        v.lc_elapsed = 0.0
        v.lc_duration = max(
            abs(v.lc_offset0) / max(cfg.lane_change_lateral_speed, 1e-6),
            cfg.lane_change_min_duration,
        )
        v.lat_vel = 0.0
        v.heading_angle = 0.0
        v.cooldown = cfg.lane_change_cooldown

        self._lane_sorted.setdefault(tgt, []).append(v)
        self._lane_sorted[tgt].sort(key=lambda x: x.s, reverse=True)

    def _advance_lane_change(self, v: Vehicle, dt: float) -> None:
        """推进换道横向轨迹。

        横移采用余弦缓动 `e(p)=0.5-0.5cos(πp)`：起止横向加速度为 0，
        比线性过渡更接近真实换道轨迹；同时对横向速度做解析求导，
        得到非零航向角，交给 OBB 做倾斜碰撞检测（两自由度）。
        """
        if not self.cfg.two_dof_lane_change:
            if v.lat > 1e-9:
                v.lat = max(0.0, v.lat - LAT_SPEED * dt)
            elif v.lat < -1e-9:
                v.lat = min(0.0, v.lat + LAT_SPEED * dt)
            if abs(v.lat) < 1e-9:
                v.lat = 0.0
                v.lane_from = -1
                v.lane_to = -1
                self.n_lane_changes += 1
            return

        v.lc_elapsed += dt
        p = 1.0 if v.lc_duration <= 0 else min(1.0, v.lc_elapsed / v.lc_duration)
        eased = 0.5 - 0.5 * math.cos(math.pi * p)
        v.lat = v.lc_offset0 * (1.0 - eased)
        if p >= 1.0:
            v.lat = 0.0
            v.lat_vel = 0.0
            v.heading_angle = 0.0
            v.lane_from = -1
            v.lane_to = -1
            v.lc_elapsed = 0.0
            v.lc_duration = 0.0
            self.n_lane_changes += 1
            return
        v.lat_vel = (
            -v.lc_offset0 * (0.5 * math.pi * math.sin(math.pi * p))
            / max(v.lc_duration, 1e-6)
        )
        v.heading_angle = math.atan2(v.lat_vel, max(v.v, 0.5))

    def _leader_in_lane(self, v: Vehicle, lane_index: int) -> Optional[Vehicle]:
        """指定车道中位于 v 前方、最近的一辆车。"""
        lst = self._lane_sorted.get(lane_index, [])
        for other in reversed(lst):
            if other.s > v.s + 1e-9:
                return other
        return None

    def _signal_wall_gap(self, v: Vehicle) -> Optional[float]:
        """红灯时，把停止线近似为一面静止墙，返回到停止线的净间距。"""
        if self.signal.vehicle_state(self.clock.t) != "red":
            return None
        lane = self.road.lane(v.lane)
        x = lane.x_of(v.s)
        if lane.direction > 0:
            x_stop = self.crosswalk.x_min - 2.0
            dist = x_stop - x
        else:
            x_stop = self.crosswalk.x_max + 2.0
            dist = x - x_stop
        if dist <= 0.0:
            return None  # 已越过停止线，不再施加约束
        return max(dist - v.length / 2.0, 0.0)

    def _integrate(self, dt: float) -> None:
        cfg = self.cfg
        for v in self.vehicles:
            props = v.props
            lead = self._leader.get(v.vid)
            if lead is not None:
                gap = max(lead.s - v.s - (lead.length + v.length) / 2.0, 0.0)
                dv = v.v - lead.v
            else:
                gap, dv = math.inf, 0.0

            # 换道期间同时受源车道前车约束（两自由度跟驰）
            if v.lc_active and v.lane_from >= 0:
                src = self._leader_in_lane(v, v.lane_from)
                if src is not None:
                    g_src = max(src.s - v.s - (src.length + v.length) / 2.0, 0.0)
                    if g_src < gap:
                        gap, dv = g_src, v.v - src.v

            # 施工区封闭端视为静止障碍：没换出去的车必须在此前停下
            if v.lane in self.closed_lanes and v.s < self.wz_start:
                wall_gap = self.wz_start - v.s - v.length / 2.0
                if wall_gap < gap:
                    gap = max(wall_gap, 0.0)
                    dv = v.v

            # 信号红灯：停止线视为静止障碍
            if self.intersection_enabled:
                stop_gap = self._signal_wall_gap(v)
                if stop_gap is not None and stop_gap < gap:
                    gap, dv = stop_gap, v.v

            # 驾驶员感知延迟（分心/疲劳时使用反应时间前的观测）
            if v.driver is not None:
                true_gap, true_dv = gap, dv
                gap, dv = v.driver.perceive(self.clock.t, gap, dv)
                # 应急反射：真实间距进入危险区时以真实观测为准，
                # 避免分心导致的持续几何穿透（近碰撞但不发生物理重叠）
                if true_gap < props.min_gap + 1.5:
                    gap, dv = true_gap, true_dv

            a = idm_accel(
                v.v, v.desired_speed, gap, dv,
                props.max_accel, props.comf_decel, props.min_gap, props.headway,
            )
            v.a = clamp_accel(a, v)

            # 兼容旧版：未启用驾驶员状态机时，保留泊松式分心急刹
            if not cfg.driver_model:
                if v.brake_timer > 0:
                    v.brake_timer -= dt
                    v.a = min(v.a, -cfg.distraction_decel)
                elif self.rng.random() < cfg.distraction_rate * dt:
                    v.brake_timer = self.rng.uniform(0.8, 2.0)

            v.v = max(0.0, v.v + v.a * dt)
            v.v = min(v.v, v.desired_speed * 1.25, self.road.lane(v.lane).speed_limit * 1.3)
            v.s += v.v * dt
            v.distance += v.v * dt

            self._speed_integral += v.v
            self._speed_samples += 1
            self._risk_sum += v.risk
            self._risk_count += 1
            self._driver_steps += 1
            if v.driver is not None and v.driver.is_impaired:
                self._impaired_steps += 1

    def _update_pet(self, t: float) -> None:
        veh_cells: Dict[int, set] = {}
        for v in self.vehicles:
            lane = self.road.lane(v.lane)
            if self.crosswalk.contains_x(lane.x_of(v.s)):
                veh_cells.setdefault(v.lane, set()).add(v.vid)
        ped_cells: Dict[int, set] = {}
        for p in self.peds.pedestrians:
            for lane in self.road.lanes:
                if abs(p.y - lane.y) <= lane.width / 2.0:
                    ped_cells.setdefault(lane.index, set()).add(p.pid)
        self.pet.update(t, veh_cells, ped_cells)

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
        if self.intersection_enabled:
            self.pet.finalize(self.clock.t)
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
        pet_min, pet_conflicts = (
            self.pet.compute() if self.intersection_enabled else (None, 0)
        )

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
            "lane_changes": self.n_lane_changes,
            "driver_impaired_ratio": round(
                self._impaired_steps / max(self._driver_steps, 1), 4
            ),
            "intersection": self.intersection_enabled,
            "intersection_x": self.cfg.intersection_x if self.intersection_enabled else None,
            "pedestrians_crossed": self.peds.total if self.intersection_enabled else 0,
            "min_pet_s": pet_min,
            "pet_conflicts": pet_conflicts,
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
