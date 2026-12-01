"""车辆类型与车辆状态。

车辆采用**质点 + 有向包围盒**的混合表示：
    - 质点用于跟驰/换道等纵向动力学计算（快、稳定）；
    - OBB 用于碰撞与最小净距计算（几何精确、可验证）。

`length` / `width` 取自常见车型，可在 config 中扩展。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .core import OBB, Vec2
from .driver import Driver


@dataclass(frozen=True)
class VehicleType:
    name: str
    length: float            # 车长（米）
    width: float             # 车宽（米）
    max_accel: float         # 最大加速度（米/秒^2）
    comf_decel: float        # 舒适减速度（米/秒^2）
    max_decel: float         # 紧急减速度（米/秒^2）
    speed_range: tuple       # 期望速度区间（米/秒）
    min_gap: float           # 静止最小车头间距（米）
    headway: float           # 期望车头时距（秒）
    weight: float            # 在交通流中的占比


VEHICLE_TYPES = {
    "car": VehicleType(
        name="小汽车", length=4.6, width=1.85,
        max_accel=2.6, comf_decel=2.2, max_decel=7.0,
        speed_range=(13.0, 18.5), min_gap=1.5, headway=0.7, weight=0.70,
    ),
    "truck": VehicleType(
        name="货车", length=9.6, width=2.5,
        max_accel=1.5, comf_decel=1.8, max_decel=6.0,
        speed_range=(9.5, 12.5), min_gap=2.5, headway=1.0, weight=0.12,
    ),
    "ebike": VehicleType(
        name="电动自行车", length=1.85, width=0.75,
        max_accel=2.0, comf_decel=2.8, max_decel=6.5,
        speed_range=(4.5, 7.5), min_gap=0.8, headway=0.6, weight=0.18,
    ),
}


@dataclass
class Vehicle:
    vid: int
    vtype: str
    lane: int
    s: float                     # 纵向路程（米）
    lat: float                   # 相对车道中心的横向偏移（米）
    v: float                     # 速度（米/秒）
    desired_speed: float         # 期望速度（米/秒）
    a: float = 0.0               # 当前加速度（米/秒^2）
    active: bool = True
    entry_time: float = 0.0
    exit_time: float = -1.0
    distance: float = 0.0        # 累计行驶距离
    # 换道状态
    lane_change_timer: float = 0.0
    cooldown: float = 0.0
    brake_timer: float = 0.0     # 分心急刹剩余时长（秒）
    # 连续换道轨迹（两自由度）
    lane_from: int = -1          # 换道源车道（-1 表示未在换道）
    lane_to: int = -1            # 换道目标车道
    lc_elapsed: float = 0.0      # 已换道时间（秒）
    lc_duration: float = 0.0     # 本次换道总时长（秒）
    lc_offset0: float = 0.0      # 换道初始横向偏移（米）
    lat_vel: float = 0.0         # 横向速度（米/秒）
    heading_angle: float = 0.0   # 相对车道轴线的航向角（弧度）

    # 交叉口转向意图（v0.3）：接近停止线时一次性决定是否左转
    turn_left: bool = False
    turn_decided: bool = False

    # 驾驶员状态机（v0.2）
    driver: Optional[Driver] = None

    # 运行时缓存（每步刷新，不参与持久化）
    gap: float = float("inf")
    rel_v: float = 0.0
    ttc: float = float("inf")
    drac: float = 0.0
    risk: float = 0.0
    leader: int = -1

    @property
    def props(self) -> VehicleType:
        return VEHICLE_TYPES[self.vtype]

    @property
    def length(self) -> float:
        return self.props.length

    @property
    def width(self) -> float:
        return self.props.width

    @property
    def lc_active(self) -> bool:
        """是否正处于连续换道过程中。"""
        return self.lane_to >= 0

    def obb(self, path) -> OBB:
        """有向包围盒：按路径切线航向与换道航向角生成。"""
        base = path.heading_at(self.s)
        ang = self.heading_angle if self.lc_active else 0.0
        c, sn = math.cos(ang), math.sin(ang)
        heading = Vec2(base.x * c - base.y * sn, base.x * sn + base.y * c)
        return OBB(path.point(self.s, self.lat), heading, self.length / 2.0, self.width / 2.0)

    def center(self, path) -> Vec2:
        return path.point(self.s, self.lat)

    def copy_state(self) -> dict:
        return {
            "vid": self.vid,
            "vtype": self.vtype,
            "lane": self.lane,
            "s": self.s,
            "lat": self.lat,
            "v": self.v,
            "a": self.a,
        }
