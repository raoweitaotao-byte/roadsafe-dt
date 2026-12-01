"""路网模型。

当前实现为一条**双向多车道路段**（城市主干路），车道中心线沿 x 轴。
之所以先做直线路段，是因为它把"跟驰—换道—冲突"三类核心机理都保留了下来，
同时让几何计算保持可验证：任意一点到车道中心线的横向距离可以解析求得，
方便对 `OBB` 碰撞检测做单元测试。

坐标约定：
    x : 沿路程方向（米）
    y : 横向（米），东行车道在 y > 0，西行车道在 y < 0
方向约定：
    direction = +1 表示沿 +x 行驶，-1 表示沿 -x 行驶。
纵向坐标：
    s 表示"自进入口起行驶的距离"，因此对两条方向都是越大越靠前，
    这样跟驰模型可以共用同一套"前车 s 更大"的逻辑。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

from .core import OBB, Vec2


@dataclass
class Lane:
    index: int
    name: str
    y: float
    direction: int          # +1 或 -1
    speed_limit: float
    width: float = 3.5
    x_start: float = 0.0
    x_end: float = 1000.0

    @property
    def length(self) -> float:
        return abs(self.x_end - self.x_start)

    def x_of(self, s: float) -> float:
        """纵向坐标 s -> 世界坐标 x。"""
        if self.direction > 0:
            return self.x_start + s
        return self.x_end - s

    def point(self, s: float, lat: float = 0.0) -> Vec2:
        """纵向坐标 s、横向偏移 lat -> 世界坐标。"""
        return Vec2(self.x_of(s), self.y + lat)

    def heading(self) -> Vec2:
        return Vec2(float(self.direction), 0.0)

    def heading_at(self, s: float) -> Vec2:
        """车道是直线，任意位置航向相同。"""
        return self.heading()

    def y_at(self, s: float) -> float:
        return self.y

    def curvature(self, s: float) -> float:
        return 0.0

    def obb(self, s: float, lat: float, length: float, width: float) -> OBB:
        """把车辆状态转成有向包围盒。"""
        return OBB(self.point(s, lat), self.heading(), length / 2.0, width / 2.0)


@dataclass
class Road:
    name: str
    lanes: List[Lane] = field(default_factory=list)

    def lane(self, index: int) -> Lane:
        return self.lanes[index]

    @property
    def num_lanes(self) -> int:
        return len(self.lanes)

    def same_direction(self, lane_index: int) -> List[int]:
        d = self.lanes[lane_index].direction
        return [i for i, ln in enumerate(self.lanes) if ln.direction == d]

    def adjacent(self, lane_index: int) -> List[int]:
        """同一行驶方向内、车道序号相邻的车道。"""
        group = self.same_direction(lane_index)
        k = group.index(lane_index)
        out = []
        if k > 0:
            out.append(group[k - 1])
        if k < len(group) - 1:
            out.append(group[k + 1])
        return out

    def is_slow_lane(self, lane_index: int) -> bool:
        """最外侧（最靠路缘）车道，用于约束非机动车。"""
        group = self.same_direction(lane_index)
        return lane_index == group[-1]

    def summary(self) -> str:
        return (
            f"{self.name}: {len(self.lanes)} 车道, "
            f"长度 {self.lanes[0].length:.0f} m, 限速 {self.lanes[0].speed_limit*3.6:.0f} km/h"
        )


def build_corridor(
    length: float = 1000.0,
    lanes_per_direction: int = 2,
    lane_width: float = 3.5,
    speed_limit: float = 16.7,
    name: str = "深南大道（示范路段）",
) -> Road:
    """构建一条双向多车道路段。

    车道编号规则：
        0 .. n-1        东行（+x），y 从内侧向外侧递增
        n .. 2n-1       西行（-x），y 从内侧向外侧递减（即负值）

    这样"同方向相邻车道"在编号上也相邻，换道逻辑更直观。
    """
    lanes: List[Lane] = []
    n = lanes_per_direction
    for i in range(n):
        lanes.append(
            Lane(
                index=i,
                name=f"东行{i + 1}车道",
                y=lane_width * (i + 0.5),
                direction=+1,
                speed_limit=speed_limit,
                width=lane_width,
                x_start=0.0,
                x_end=length,
            )
        )
    for i in range(n):
        lanes.append(
            Lane(
                index=n + i,
                name=f"西行{i + 1}车道",
                y=-lane_width * (i + 0.5),
                direction=-1,
                speed_limit=speed_limit,
                width=lane_width,
                x_start=0.0,
                x_end=length,
            )
        )
    return Road(name=name, lanes=lanes)


# ---------------------------------------------------------------- 路径抽象（v0.3）
@dataclass
class StraightPath:
    """南北向直行引道：沿 y 轴，x 固定。

    direction = +1 为北行（+y），-1 为南行（-y）。
    """

    index: int
    name: str
    x: float
    direction: int
    y_start: float
    y_end: float
    speed_limit: float
    width: float = 3.5
    path_type: str = "cross"

    @property
    def length(self) -> float:
        return abs(self.y_end - self.y_start)

    def y_of(self, s: float) -> float:
        return self.y_start + self.direction * s

    def point(self, s: float, lat: float = 0.0) -> Vec2:
        return Vec2(self.x + lat, self.y_of(s))

    def heading_at(self, s: float) -> Vec2:
        return Vec2(0.0, float(self.direction))

    def x_of(self, s: float) -> float:
        return self.x

    def y_at(self, s: float) -> float:
        return self.y_of(s)

    def curvature(self, s: float) -> float:
        return 0.0


@dataclass
class TurnPath:
    """四分之一圆弧转向轨迹。

    圆心 center、半径 radius，极角从 theta0 到 theta1；
    direction = +1 逆时针、-1 顺时针。起终点切线即车辆航向，
    因此与车道中心线在连接处**航向连续**。
    """

    index: int
    name: str
    center: Vec2
    radius: float
    theta0: float
    theta1: float
    direction: int
    speed_limit: float
    width: float = 3.5
    path_type: str = "turn"

    @property
    def length(self) -> float:
        return abs(self.theta1 - self.theta0) * self.radius

    def _theta(self, s: float) -> float:
        return self.theta0 + self.direction * s / max(self.radius, 1e-9)

    def point(self, s: float, lat: float = 0.0) -> Vec2:
        th = self._theta(s)
        radial = Vec2(math.cos(th), math.sin(th))
        if self.direction > 0:
            normal = Vec2(-math.sin(th), math.cos(th))  # 左法向
        else:
            normal = Vec2(math.sin(th), -math.cos(th))
        return self.center + radial * self.radius + normal * lat

    def heading_at(self, s: float) -> Vec2:
        th = self._theta(s)
        if self.direction > 0:
            return Vec2(-math.sin(th), math.cos(th))
        return Vec2(math.sin(th), -math.cos(th))

    def y_at(self, s: float) -> float:
        return self.point(s, 0.0).y

    def curvature(self, s: float) -> float:
        return 1.0 / max(self.radius, 1e-9)


def build_intersection_paths(
    road: Road,
    x: float,
    crosswalk_width: float,
    radius: float,
    cross_length: float,
    speed_limit: float,
    first_index: int,
    stop_margin: float = 2.0,
) -> "IntersectionPaths":
    """构建南北向直行引道与东西向左转圆弧。

    停止线取人行横道外缘再退 `stop_margin` 米；左转圆弧从停止线出发，
    终止于南北向引道中心线，保证几何与航向连续。
    """
    n = len(road.same_direction(0))
    east_inner = road.same_direction(0)[0]
    west_inner = road.same_direction(n)[0]
    y_eb = road.lane(east_inner).y
    y_wb = road.lane(west_inner).y

    stop_offset = crosswalk_width / 2.0 + stop_margin
    x_stop_e = x - stop_offset
    x_stop_w = x + stop_offset

    idx = first_index
    north = StraightPath(
        index=idx, name="北行直行", x=x_stop_e + radius, direction=+1,
        y_start=-cross_length, y_end=cross_length,
        speed_limit=speed_limit, width=road.lane(0).width,
    )
    idx += 1
    south = StraightPath(
        index=idx, name="南行直行", x=x_stop_w - radius, direction=-1,
        y_start=cross_length, y_end=-cross_length,
        speed_limit=speed_limit, width=road.lane(0).width,
    )
    idx += 1
    east_left = TurnPath(
        index=idx, name="东行左转", center=Vec2(x_stop_e, y_eb + radius),
        radius=radius, theta0=-math.pi / 2.0, theta1=0.0, direction=+1,
        speed_limit=speed_limit, width=road.lane(east_inner).width,
    )
    idx += 1
    west_left = TurnPath(
        index=idx, name="西行左转", center=Vec2(x_stop_w, y_wb - radius),
        radius=radius, theta0=math.pi / 2.0, theta1=math.pi, direction=+1,
        speed_limit=speed_limit, width=road.lane(west_inner).width,
    )
    return IntersectionPaths(
        x=x,
        stop_offset=stop_offset,
        radius=radius,
        north=north,
        south=south,
        east_left=east_left,
        west_left=west_left,
        east_inner_lane=east_inner,
        west_inner_lane=west_inner,
        y_east_inner=y_eb,
        y_west_inner=y_wb,
    )


@dataclass
class IntersectionPaths:
    """交叉口的附加路径集合（南北直行 + 东西左转）。"""

    x: float
    stop_offset: float
    radius: float
    north: StraightPath
    south: StraightPath
    east_left: TurnPath
    west_left: TurnPath
    east_inner_lane: int
    west_inner_lane: int
    y_east_inner: float
    y_west_inner: float

    def all(self) -> List[object]:
        return [self.north, self.south, self.east_left, self.west_left]

    def turn_path_for_lane(self) -> Dict[int, int]:
        return {
            self.east_inner_lane: self.east_left.index,
            self.west_inner_lane: self.west_left.index,
        }
