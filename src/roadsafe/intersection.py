"""信号交叉口（行人过街）与 PET 冲突指标（v0.2）。

v0.1 的路网只有直线路段 + 施工区，缺失交叉冲突。本模块补上：

1. **信号控制**：机动车相位（绿/黄/全红）与行人相位（绿/闪绿）交替；
   车辆在红灯期间必须在停止线前停车。
2. **行人实体（VRU）**：行人相位内以泊松到达生成，按 1.25 m/s 横穿车道。
3. **PET（Post-Encroachment Time，后侵入时间）**：冲突区域被两类道路使用者
   先后占用的时间间隔。PET 越小越危险，PET → 0 表示几乎同时占用
   （接近事故），这是交叉口安全评价的国际通用指标（与 TTC 互补）。

与 v0.1 的 OBB 碰撞检测不同，行人不进入车辆包围盒碰撞判定，
而是用 PET 这一"接近事故"的替代指标量化车-人冲突，符合交通工程惯例。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

PHASE_GREEN = 0
PHASE_YELLOW = 1
PHASE_ALL_RED = 2
PHASE_WALK = 3
PHASE_FLASH = 4

PHASE_NAMES = {
    PHASE_GREEN: "green",
    PHASE_YELLOW: "yellow",
    PHASE_ALL_RED: "all_red",
    PHASE_WALK: "walk",
    PHASE_FLASH: "flash",
}


@dataclass
class SignalController:
    green: float = 18.0
    yellow: float = 3.0
    all_red: float = 2.0
    walk: float = 12.0
    flash: float = 5.0

    @property
    def cycle(self) -> float:
        return self.green + self.yellow + self.all_red + self.walk + self.flash

    def phase_at(self, t: float) -> Tuple[int, float]:
        """返回 (相位, 该相位内已过时间)。"""
        cyc = self.cycle
        if cyc <= 0:
            return PHASE_GREEN, 0.0
        local = t % cyc
        acc = 0.0
        for phase, dur in (
            (PHASE_GREEN, self.green),
            (PHASE_YELLOW, self.yellow),
            (PHASE_ALL_RED, self.all_red),
            (PHASE_WALK, self.walk),
            (PHASE_FLASH, self.flash),
        ):
            if local < acc + dur:
                return phase, local - acc
            acc += dur
        return PHASE_GREEN, 0.0

    def vehicle_state(self, t: float) -> str:
        phase, _ = self.phase_at(t)
        if phase in (PHASE_GREEN, PHASE_YELLOW):
            return "green" if phase == PHASE_GREEN else "yellow"
        return "red"

    def pedestrian_state(self, t: float) -> str:
        phase, _ = self.phase_at(t)
        if phase == PHASE_WALK:
            return "walk"
        if phase == PHASE_FLASH:
            return "flash"
        return "dont_walk"


@dataclass
class Crosswalk:
    x: float = 300.0
    width: float = 6.0

    @property
    def x_min(self) -> float:
        return self.x - self.width / 2.0

    @property
    def x_max(self) -> float:
        return self.x + self.width / 2.0

    def contains_x(self, x: float) -> bool:
        return self.x_min <= x <= self.x_max


@dataclass
class Pedestrian:
    """横穿车道的行人。y 从一侧路缘走向另一侧。"""

    pid: int
    x: float
    y: float
    y_target: float
    v: float = 1.25
    active: bool = True
    entry_time: float = 0.0

    def update(self, dt: float) -> None:
        step = self.v * dt
        if abs(self.y_target - self.y) <= step:
            self.y = self.y_target
            self.active = False
        else:
            self.y += math.copysign(step, self.y_target - self.y)


class PedestrianManager:
    """行人到达、移动与回收。"""

    def __init__(
        self,
        crosswalk: Crosswalk,
        speed: float,
        flow: float,
        road_half_width: float,
        seed: int = 0,
    ) -> None:
        self.crosswalk = crosswalk
        self.speed = speed
        self.flow = flow
        self.road_half_width = road_half_width
        self.rng = random.Random(seed)
        self.pedestrians: List[Pedestrian] = []
        self._next_id = 0
        self.total = 0

    def step(self, t: float, dt: float, signal: SignalController) -> None:
        state = signal.pedestrian_state(t)
        # 行人相位内按泊松到达；但只允许在"来得及清空"的时间窗内放行，
        # 否则行人会在机动车绿灯时仍滞留于人行横道，制造人为冲突。
        if state == "walk":
            phase, elapsed = signal.phase_at(t)
            crossing_time = 2.0 * (self.road_half_width + 0.5) / max(self.speed, 1e-6)
            cutoff = signal.walk + signal.flash - crossing_time - 0.5
            if elapsed < max(cutoff, 0.5) and self.rng.random() < self.flow * dt:
                self._spawn(t)
        for p in self.pedestrians:
            p.update(dt)
        alive = []
        for p in self.pedestrians:
            if p.active:
                alive.append(p)
        self.pedestrians = alive

    def _spawn(self, t: float) -> None:
        side = 1.0 if self.rng.random() < 0.5 else -1.0
        y0 = side * (self.road_half_width + 0.5)
        y1 = -side * (self.road_half_width + 0.5)
        x = self.rng.uniform(self.crosswalk.x_min + 0.4, self.crosswalk.x_max - 0.4)
        self.pedestrians.append(
            Pedestrian(
                pid=self._next_id,
                x=x,
                y=y0,
                y_target=y1,
                v=self.speed * self.rng.uniform(0.85, 1.15),
                entry_time=t,
            )
        )
        self._next_id += 1
        self.total += 1

    def in_zone(self) -> List[int]:
        return [p.pid for p in self.pedestrians]


@dataclass
class _Interval:
    start: float
    end: Optional[float] = None


class PETMonitor:
    """按**车道冲突点**记录占用区间，事后计算车-人 PET。

    人行横道与每条车道的交点是一个独立冲突点：只有同一车道内
    车辆与行人的占用才构成潜在冲突，避免把对向车道误判为同时占用。
    """

    def __init__(self, threshold: float = 3.0) -> None:
        self.threshold = threshold
        # (lane, kind, entity_id) -> 进入冲突点的时刻
        self._open: Dict[Tuple[int, str, int], float] = {}
        self.veh_intervals: List[Tuple[float, float, int, int]] = []
        self.ped_intervals: List[Tuple[float, float, int, int]] = []
        self.min_pet: float = math.inf

    def update(
        self,
        t: float,
        veh_cells: Dict[int, set],
        ped_cells: Dict[int, set],
    ) -> None:
        # 关闭已离开的占用区间
        for key in list(self._open):
            lane, kind, eid = key
            cells = veh_cells if kind == "veh" else ped_cells
            if eid in cells.get(lane, ()):
                continue
            start = self._open.pop(key)
            if t > start:
                target = self.veh_intervals if kind == "veh" else self.ped_intervals
                target.append((start, t, lane, eid))
        # 开启新的占用区间
        for lane, ids in veh_cells.items():
            for vid in ids:
                self._open.setdefault((lane, "veh", vid), t)
        for lane, ids in ped_cells.items():
            for pid in ids:
                self._open.setdefault((lane, "ped", pid), t)

    def finalize(self, t: float) -> None:
        for key, start in list(self._open.items()):
            self._open.pop(key)
            if t > start:
                lane, kind, eid = key
                target = self.veh_intervals if kind == "veh" else self.ped_intervals
                target.append((start, t, lane, eid))

    def compute(self) -> Tuple[Optional[float], int]:
        """返回 (最小 PET, PET 冲突数)，只在同一车道冲突点内配对。"""
        if not self.veh_intervals or not self.ped_intervals:
            return None, 0
        min_pet = math.inf
        conflicts = 0
        for vs, ve, v_lane, _vid in self.veh_intervals:
            for ps, pe, p_lane, _pid in self.ped_intervals:
                if v_lane != p_lane:
                    continue
                if ve < ps:
                    pet = ps - ve
                elif pe < vs:
                    pet = vs - pe
                else:
                    pet = 0.0
                min_pet = min(min_pet, pet)
                if pet < self.threshold:
                    conflicts += 1
        if not math.isfinite(min_pet):
            return None, 0
        self.min_pet = min_pet
        return round(min_pet, 3), conflicts
