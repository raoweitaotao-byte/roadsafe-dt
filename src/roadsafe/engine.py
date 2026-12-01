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
    FLOW_EW_LEFT,
    FLOW_EW_THROUGH,
    FLOW_NS,
    ConflictZonePET,
    Crosswalk,
    PedestrianManager,
    PETMonitor,
    SignalController,
)
from .lane_change import plan_lane_change, quintic
from .network import Road, StraightPath, TurnPath, build_corridor, build_intersection_paths
from .safety import SafetyMonitor
from .vehicle import VEHICLE_TYPES, Vehicle

TYPE_ID = {"car": 0, "truck": 1, "ebike": 2}
PED_TYPE = 3
PED_VID_OFFSET = 1_000_000
LAT_SPEED = 1.0  # 兼容旧版换道的横向速度（米/秒）

COLUMNS = [
    "t", "vid", "type", "lane", "s", "x", "y",
    "v", "a", "gap", "rel_v", "ttc", "drac", "risk", "lat",
    "kind", "heading",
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

        # 信号交叉口 + 行人过街 + 转向路径
        self.intersection_enabled = bool(cfg.intersection)
        self.crosswalk = Crosswalk(cfg.intersection_x, cfg.crosswalk_width)
        self.signal = SignalController(
            cfg.signal_green, cfg.signal_yellow, cfg.signal_all_red,
            cfg.signal_walk, cfg.signal_flash,
            left=cfg.signal_left, left_yellow=cfg.signal_left_yellow,
            ns=cfg.signal_ns, ns_yellow=cfg.signal_ns_yellow,
        )
        half_width = cfg.lane_width * cfg.lanes_per_direction
        self.half_width = half_width
        self.peds = PedestrianManager(
            self.crosswalk, cfg.pedestrian_speed, cfg.pedestrian_flow,
            road_half_width=half_width, seed=cfg.seed + 17,
        )
        self.pet = PETMonitor(cfg.pet_threshold)
        self.cross_pet = ConflictZonePET(cfg.pet_threshold)

        # 附加路径：南北直行引道 + 东西左转圆弧
        self._extra_paths: Dict[int, object] = {}
        self.intersection_paths = None
        if self.intersection_enabled:
            self.intersection_paths = build_intersection_paths(
                self.road, cfg.intersection_x, cfg.crosswalk_width,
                cfg.turn_radius, cfg.cross_length, cfg.speed_limit,
                first_index=self.road.num_lanes,
            )
            for path in self.intersection_paths.all():
                self._extra_paths[path.index] = path
        self._path_ids = list(range(self.road.num_lanes)) + sorted(self._extra_paths)
        self.turn_path_for_lane = (
            self.intersection_paths.turn_path_for_lane()
            if self.intersection_paths is not None else {}
        )
        self.stop_offset = (
            self.intersection_paths.stop_offset if self.intersection_paths is not None else 0.0
        )

        self.n_exited = 0
        self.n_spawned = 0
        self.n_lane_changes = 0
        self.n_left_turns = 0
        self.n_ns_exited = 0
        self._speed_integral = 0.0
        self._speed_samples = 0
        self._risk_sum = 0.0
        self._risk_count = 0
        self._impaired_steps = 0
        self._driver_steps = 0

        self._prefill()

    # ------------------------------------------------------------ 初始化
    def _prefill(self) -> None:
        """在路网上预置一批车辆，避免仿真开始时路面空荡。

        预置车辆避开交叉口冲突区，否则 t=0 就存在"东西向与南北向同时占用"，
        会制造并不真实的 PET=0 冲突。
        """
        margin = self.stop_offset + self.cfg.turn_radius
        for lane in self.road.lanes:
            if lane.index in self.closed_lanes:
                continue
            s = self.rng.uniform(25.0, 55.0)
            while s < lane.length - 30.0:
                x = lane.x_of(s)
                if abs(x - self.cfg.intersection_x) > margin:
                    self._add_vehicle(lane.index, s)
                s += self.rng.uniform(34.0, 64.0)
        if self.intersection_paths is not None:
            for path in (self.intersection_paths.north, self.intersection_paths.south):
                s = self.rng.uniform(20.0, 50.0)
                while s < path.length - 30.0:
                    if abs(path.y_of(s)) > margin:
                        self._add_cross_vehicle(path.index, s)
                    s += self.rng.uniform(60.0, 90.0)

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

    def _add_cross_vehicle(self, path_id: int, s: float) -> Optional[Vehicle]:
        """南北向直行引道发车（只有机动车）。"""
        vtype = "truck" if self.rng.random() < 0.1 else "car"
        props = VEHICLE_TYPES[vtype]
        if not self._place_ok(path_id, s, props.length):
            return None
        path = self.path(path_id)
        v0 = min(self.rng.uniform(*props.speed_range), path.speed_limit)
        veh = Vehicle(
            vid=self._next_id,
            vtype=vtype,
            lane=path_id,
            s=s,
            lat=0.0,
            v=v0 * 0.9,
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
    def path(self, path_id: int):
        """按 id 解析路径：车道（0..N-1）或交叉口附加路径。"""
        if path_id < self.road.num_lanes:
            return self.road.lane(path_id)
        return self._extra_paths[path_id]

    def _rebuild_index(self) -> None:
        self._lane_sorted = {i: [] for i in self._path_ids}
        for v in self.vehicles:
            self._lane_sorted.setdefault(v.lane, []).append(v)
            # 换道过程中仍保留在源车道索引中：否则源车道后车会立刻把
            # 换道车"忘掉"并加速挤入其横向轨迹，造成侧面冲突。
            if v.lc_active and 0 <= v.lane_from < self.road.num_lanes:
                self._lane_sorted.setdefault(v.lane_from, []).append(v)
        self._leader = {}
        for lane_id, lst in self._lane_sorted.items():
            lst.sort(key=lambda x: x.s, reverse=True)
            for k, v in enumerate(lst):
                if v.vid not in self._leader:
                    self._leader[v.vid] = lst[k - 1] if k > 0 else None

    def leader_of(self, v: Vehicle) -> Optional[Vehicle]:
        return self._leader.get(v.vid)

    def lane_of(self, v: Vehicle):
        return self.path(v.lane)

    def _wz_wall_s(self, lane_index: int) -> float:
        """施工区封闭端在该车道 s 坐标下的位置。"""
        lane = self.road.lane(lane_index)
        if lane.direction > 0:
            return self.wz_start
        return lane.length - (self.wz_start + self.cfg.workzone_length)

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

    def _try_spawn_cross(self, dt: float) -> None:
        if self.intersection_paths is None:
            return
        for path in (self.intersection_paths.north, self.intersection_paths.south):
            if self.rng.random() > dt / max(self.cfg.ns_spawn_headway, 0.2):
                continue
            lst = self._lane_sorted.get(path.index, [])
            rear_s = lst[-1].s if lst else math.inf
            rear_len = lst[-1].length if lst else 0.0
            need = (rear_len + 5.0) / 2.0 + 8.0
            if rear_s - need > 2.0:
                self._add_cross_vehicle(path.index, 2.0)

    # ------------------------------------------------------------ 单步
    def _step(self) -> None:
        cfg = self.cfg
        dt = cfg.dt
        self._rebuild_index()

        self._try_spawn(dt)
        self._try_spawn_cross(dt)
        self._rebuild_index()

        # 驾驶员状态机推进（正常 / 分心 / 疲劳）
        for v in self.vehicles:
            if v.driver is None:
                v.driver = Driver.make(self.rng, cfg)
            v.driver.update(self.rng, dt, cfg)

        # 接近停止线时一次性决定左转意图（避免在内侧车道被施工区困住）
        self._assign_turn_intent()

        # 连续换道（两自由度）：先推进进行中的换道，再处理新的换道决策
        if cfg.lane_change:
            for v in self.vehicles:
                if v.lc_active:
                    self._advance_lane_change(v, dt)
                    continue
                # 南北引道 / 转向轨迹上的车辆不换道；左转车保持在最内侧车道
                if v.lane >= self.road.num_lanes or v.turn_left:
                    continue
                if v.cooldown > 0:
                    v.cooldown -= dt
                    continue
                tgt = lane_change_decision(
                    v, self.road, self._lane_sorted, self.rng,
                    cfg.lane_change_cooldown, cfg.lane_change_prob, dt,
                    mandatory=(
                        v.lane in self.closed_lanes
                        and v.s > self._wz_wall_s(v.lane) - cfg.workzone_warn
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
        self._enforce_no_overlap()

        # 信号交叉口：行人推进 + 冲突区占用（PET）
        if self.intersection_enabled:
            t_now = self.clock.t
            self.peds.step(t_now, dt, self.signal)
            self._update_pet(t_now)
            self._update_cross_pet(t_now)
            self._check_crossing(t_now)

        # 驶离
        alive: List[Vehicle] = []
        for v in self.vehicles:
            path = self.path(v.lane)
            if v.s >= path.length:
                if isinstance(path, TurnPath):
                    if self._merge_turn_exit(v, path):
                        self.n_left_turns += 1
                        alive.append(v)
                    else:
                        # 出口被南北向车流占用：在圆弧**末端之前**等待，
                        # 避免车身直接停在汇入点上与南北向车辆重叠
                        v.s = min(v.s, max(0.0, path.length - v.length - 0.5))
                        v.v = 0.0
                        alive.append(v)
                    continue
                v.exit_time = self.clock.t
                v.active = False
                self.n_exited += 1
                if isinstance(path, StraightPath):
                    self.n_ns_exited += 1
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
        plan = plan_lane_change(
            v.lc_offset0, v.v,
            a_lat_max=cfg.lane_change_max_a_lat,
            jerk_max=cfg.lane_change_max_jerk,
            heading_max=math.radians(cfg.lane_change_max_heading),
            min_duration=cfg.lane_change_min_duration,
        )
        v.lc_duration = plan.duration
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
        if v.lc_elapsed >= v.lc_duration:
            v.lat = 0.0
            v.lat_vel = 0.0
            v.heading_angle = 0.0
            v.lane_from = -1
            v.lane_to = -1
            v.lc_elapsed = 0.0
            v.lc_duration = 0.0
            self.n_lane_changes += 1
            return
        y, ydot, _yddot = quintic(v.lc_offset0, v.lc_duration, v.lc_elapsed)
        v.lat = y
        v.lat_vel = ydot
        v.heading_angle = math.atan2(ydot, max(v.v, 0.5))

    def _leader_in_lane(self, v: Vehicle, lane_index: int) -> Optional[Vehicle]:
        """指定路径中位于 v 前方、最近的一辆车。"""
        lst = self._lane_sorted.get(lane_index, [])
        for other in reversed(lst):
            if other.s > v.s + 1e-9:
                return other
        return None

    def _assign_turn_intent(self) -> None:
        """车辆进入交叉口引道后一次性决定是否左转。

        不在发车时决定：施工区可能位于某方向交叉口**上游**，若早早锁定
        "必须左转"，车辆会因不能换道而被封闭车道困住。因此只在距停止线
        `turn_intent_distance` 内、且已在内侧车道时做一次伯努利决策。
        """
        if not self.turn_path_for_lane:
            return
        for v in self.vehicles:
            if v.turn_decided or v.turn_left or v.lane >= self.road.num_lanes:
                continue
            if v.lane not in self.turn_path_for_lane:
                continue
            lane = self.road.lane(v.lane)
            x = lane.x_of(v.s)
            if lane.direction > 0:
                dist = (self.crosswalk.x_min - 2.0) - x
            else:
                dist = x - (self.crosswalk.x_max + 2.0)
            if dist < 0.0:
                continue
            if dist > self.cfg.turn_intent_distance:
                continue
            v.turn_decided = True
            if self.rng.random() < self.cfg.left_turn_ratio:
                v.turn_left = True

    def _turn_speed_cap(self, v: Vehicle) -> float:
        """左转车接近停止线时的速度上限，保证进入圆弧前已降到可接受速度。"""
        if not v.turn_left:
            return math.inf
        tpid = self.turn_path_for_lane.get(v.lane)
        if tpid is None:
            return math.inf
        turn = self._extra_paths[tpid]
        v_turn = math.sqrt(
            self.cfg.lane_change_max_a_lat / max(turn.curvature(0.0), 1e-9)
        )
        lane = self.road.lane(v.lane)
        x = lane.x_of(v.s)
        if lane.direction > 0:
            x_stop = self.crosswalk.x_min - 2.0
            dist = x_stop - x
        else:
            x_stop = self.crosswalk.x_max + 2.0
            dist = x - x_stop
        return math.sqrt(v_turn * v_turn + 2.0 * v.props.comf_decel * max(dist, 0.0))

    def _maybe_enter_turn(self, v: Vehicle) -> None:
        """左转车越过停止线后切换到圆弧轨迹。"""
        if not v.turn_left:
            return
        tpid = self.turn_path_for_lane.get(v.lane)
        if tpid is None:
            return
        if self.signal.ew_left_state(self.clock.t) not in ("green", "yellow"):
            return
        lane = self.road.lane(v.lane)
        x = lane.x_of(v.s)
        if lane.direction > 0:
            s0 = x - (self.crosswalk.x_min - 2.0)
        else:
            s0 = (self.crosswalk.x_max + 2.0) - x
        if s0 < 0.0:
            return
        v.lane = tpid
        v.s = s0
        v.lat = 0.0
        v.lane_from = -1
        v.lane_to = -1
        v.heading_angle = 0.0
        v.lat_vel = 0.0
        v.turn_left = False

    def _merge_turn_exit(self, v: Vehicle, turn: TurnPath) -> bool:
        """左转圆弧结束后并入南北向直行引道，而不是凭空消失。"""
        if self.intersection_paths is None:
            return False
        if turn is self.intersection_paths.east_left:
            target = self.intersection_paths.north
        elif turn is self.intersection_paths.west_left:
            target = self.intersection_paths.south
        else:
            return False
        y = turn.point(turn.length, 0.0).y
        s_new = (y - target.y_start) * target.direction
        if s_new < 0.0 or s_new > target.length:
            return False
        if not self._place_ok(target.index, s_new, v.length):
            return False
        v.lane = target.index
        v.s = s_new
        v.lat = 0.0
        v.heading_angle = 0.0
        return True

    def _signal_wall_gap(self, v: Vehicle) -> Optional[float]:
        """把停止线近似为静止墙，返回到停止线的净间距。

        东西直行、东西左转、南北直行分别由各自的相位控制；
        左转车只有在受保护左转相位（绿/黄）才能越过停止线。
        """
        t = self.clock.t
        if v.lane >= self.road.num_lanes:
            path = self._extra_paths.get(v.lane)
            if not isinstance(path, StraightPath):
                return None
            if self.signal.ns_state(t) != "red":
                return None
            y = path.y_of(v.s)
            if path.direction > 0:
                y_stop = -(self.half_width + 2.0)
                dist = y_stop - y
            else:
                y_stop = self.half_width + 2.0
                dist = y - y_stop
            if dist <= 0.0:
                return None
            return max(dist - v.length / 2.0, 0.0)

        lane = self.road.lane(v.lane)
        is_left = v.turn_left and v.lane in self.turn_path_for_lane
        state = self.signal.ew_left_state(t) if is_left else self.signal.ew_through_state(t)
        if state != "red":
            return None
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

            # 施工区封闭端视为静止障碍：没换出去的车必须在此前停下。
            # 西行车沿 -x 行驶，s 从路段末端起算，封闭端对应的 s 与东行不同。
            if v.lane in self.closed_lanes:
                s_wall = self._wz_wall_s(v.lane)
                if v.s < s_wall:
                    wall_gap = s_wall - v.s - v.length / 2.0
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
                # 避免分心导致的持续几何穿透（近碰撞但不发生物理重叠）。
                # 包络取 1.5 秒安全时距，高速时更早介入、低速时保留认知延迟。
                if true_gap < props.min_gap + max(1.5, v.v * 1.5):
                    gap, dv = true_gap, true_dv

            # 左转车接近停止线时按圆弧可接受速度平滑降速
            v0_eff = min(v.desired_speed, self._turn_speed_cap(v))
            a = idm_accel(
                v.v, v0_eff, gap, dv,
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
            path = self.path(v.lane)
            if isinstance(path, TurnPath):
                v_turn = math.sqrt(
                    cfg.lane_change_max_a_lat / max(path.curvature(v.s), 1e-9)
                )
                v.v = min(v.v, v_turn)
            else:
                v.v = min(v.v, v.desired_speed * 1.25, path.speed_limit * 1.3)
            v.s += v.v * dt
            v.distance += v.v * dt

            # 左转车越过停止线后切换到圆弧轨迹
            if v.lane < self.road.num_lanes:
                self._maybe_enter_turn(v)

            self._speed_integral += v.v
            self._speed_samples += 1
            self._risk_sum += v.risk
            self._risk_count += 1
            self._driver_steps += 1
            if v.driver is not None and v.driver.is_impaired:
                self._impaired_steps += 1

    def _enforce_no_overlap(self) -> None:
        """硬性非穿透约束（数值安全网）。

        IDM 是软约束模型，离散积分与认知延迟会让静止排队时车头间距
        偶尔比车长小几厘米，从而被 OBB 判为"碰撞"。这里在每个时间步后
        按路径从前到后做一次几何投影：若后车中心距小于两车半长之和，
        则把后车推回到刚好接触的位置，并把速度压到不高于前车。
        这是微仿真中常见的硬约束保护，不改变正常跟驰行为。
        """
        gap_buffer = 0.05
        for path_id in self._path_ids:
            group = [v for v in self.vehicles if v.lane == path_id]
            if len(group) < 2:
                continue
            group.sort(key=lambda x: x.s, reverse=True)
            for i in range(len(group) - 1):
                front = group[i]
                back = group[i + 1]
                min_center = (front.length + back.length) / 2.0 + gap_buffer
                if front.s - back.s < min_center:
                    back.s = front.s - min_center
                    if back.v > front.v:
                        back.v = front.v
                    if back.a > 0.0:
                        back.a = 0.0

    def _update_pet(self, t: float) -> None:
        veh_cells: Dict[int, set] = {}
        for v in self.vehicles:
            if v.lane >= self.road.num_lanes:
                continue
            lane = self.road.lane(v.lane)
            if self.crosswalk.contains_x(lane.x_of(v.s)):
                veh_cells.setdefault(v.lane, set()).add(v.vid)
        ped_cells: Dict[int, set] = {}
        for p in self.peds.pedestrians:
            for lane in self.road.lanes:
                if abs(p.y - lane.y) <= lane.width / 2.0:
                    ped_cells.setdefault(lane.index, set()).add(p.pid)
        self.pet.update(t, veh_cells, ped_cells)

    def _update_cross_pet(self, t: float) -> None:
        # 只统计**路口内部**：不含停止线前的排队车辆，否则会把
        # "东西向排队等待 + 南北向放行"误判为同时占用（PET=0）。
        margin = self.stop_offset
        x0 = self.cfg.intersection_x - margin
        x1 = self.cfg.intersection_x + margin
        y0, y1 = -self.half_width, self.half_width
        occupancy: Dict[str, set] = {
            FLOW_EW_THROUGH: set(), FLOW_EW_LEFT: set(), FLOW_NS: set(),
        }
        for v in self.vehicles:
            p = self.path(v.lane).point(v.s, v.lat)
            if not (x0 <= p.x <= x1 and y0 <= p.y <= y1):
                continue
            if v.lane >= self.road.num_lanes:
                flow = FLOW_EW_LEFT if isinstance(self._extra_paths[v.lane], TurnPath) else FLOW_NS
            else:
                flow = FLOW_EW_THROUGH
            occupancy[flow].add(v.vid)
        self.cross_pet.update(t, occupancy)

    def _check_crossing(self, t: float) -> None:
        if self.intersection_paths is None:
            return
        margin = self.stop_offset + self.cfg.turn_radius
        self.monitor.check_crossing(
            t, self.vehicles, lambda v: self.path(v.lane),
            (self.cfg.intersection_x - margin, self.cfg.intersection_x + margin),
            (-self.half_width - 2.0, self.half_width + 2.0),
        )

    # ------------------------------------------------------------ 记录
    def _record(self) -> None:
        t = self.clock.t
        for v in self.vehicles:
            path = self.path(v.lane)
            p = path.point(v.s, v.lat)
            h = path.heading_at(v.s)
            hx, hy = h.x, h.y
            if v.lc_active:
                c, sn = math.cos(v.heading_angle), math.sin(v.heading_angle)
                hx, hy = h.x * c - h.y * sn, h.x * sn + h.y * c
            heading = math.atan2(hy, hx)
            kind = TYPE_ID[v.vtype]
            self.frames.append([
                t, v.vid, kind, v.lane, v.s, p.x, p.y,
                v.v, v.a,
                v.gap if math.isfinite(v.gap) else 1e4,
                v.rel_v,
                v.ttc if math.isfinite(v.ttc) else 1e4,
                v.drac, v.risk, v.lat,
                kind, heading,
            ])
        if self.intersection_enabled:
            for ped in self.peds.pedestrians:
                heading = math.pi / 2.0 if ped.y_target >= ped.y else -math.pi / 2.0
                self.frames.append([
                    t, PED_VID_OFFSET + ped.pid, PED_TYPE, -1, 0.0,
                    ped.x, ped.y, ped.v, 0.0, 1e4, 0.0, 1e4, 0.0, 0.0, 0.0,
                    PED_TYPE, heading,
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
            self.cross_pet.finalize(self.clock.t)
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
        cross_pet_min, cross_pet_conflicts = (
            self.cross_pet.compute() if self.intersection_enabled else (None, 0)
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
            "cross_pet_s": cross_pet_min,
            "cross_pet_conflicts": cross_pet_conflicts,
            "left_turns": self.n_left_turns,
            "ns_through_exits": self.n_ns_exited,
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
