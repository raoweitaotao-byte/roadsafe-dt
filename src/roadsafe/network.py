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

from dataclasses import dataclass, field
from typing import List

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
