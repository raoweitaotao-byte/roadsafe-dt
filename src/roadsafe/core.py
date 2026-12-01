"""几何与时间基元。

本模块提供两类"精度"的基础设施：

1. **时间**：`SimClock` 以**整数微秒**为内部时间基，避免浮点累加漂移。
   例如 dt = 0.001 s 时，每步固定推进 1000 us，10 万步后的累计误差为 0。
2. **几何**：`Vec2` / `OBB` 全部使用 Python 双精度（IEEE-754 binary64），
   碰撞检测容差以米为单位，可配置到 1 mm（`MM`）。

这些是**仿真数值精度**，用于保证同一随机种子下结果可复现，
不是对真实世界的测量精度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

# 常用单位换算
MM = 1e-3  # 毫米 -> 米
CM = 1e-2
US = 1e-6  # 微秒 -> 秒
MS = 1e-3


@dataclass(frozen=True, slots=True)
class Vec2:
    """二维向量（双精度）。"""

    x: float = 0.0
    y: float = 0.0

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, k: float) -> "Vec2":
        return Vec2(self.x * k, self.y * k)

    __rmul__ = __mul__

    def __truediv__(self, k: float) -> "Vec2":
        return Vec2(self.x / k, self.y / k)

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: "Vec2") -> float:
        return self.x * other.y - self.y * other.x

    @property
    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def norm2(self) -> float:
        return self.x * self.x + self.y * self.y

    def unit(self) -> "Vec2":
        n = self.norm
        if n < 1e-12:
            return Vec2(1.0, 0.0)
        return Vec2(self.x / n, self.y / n)

    def perp(self) -> "Vec2":
        """逆时针旋转 90 度。"""
        return Vec2(-self.y, self.x)

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return f"Vec2({self.x:.4f}, {self.y:.4f})"


@dataclass(frozen=True, slots=True)
class OBB:
    """有向包围盒（Oriented Bounding Box），用于车辆几何包络。

    center   : 几何中心
    heading  : 纵向单位向量
    half_len : 纵向半长（车长的一半）
    half_wid : 横向半宽（车宽的一半）
    """

    center: Vec2
    heading: Vec2
    half_len: float
    half_wid: float

    def axes(self) -> Tuple[Vec2, Vec2]:
        u = self.heading.unit()
        return u, u.perp()

    def corners(self) -> Tuple[Vec2, Vec2, Vec2, Vec2]:
        u, v = self.axes()
        hl, hw = self.half_len, self.half_wid
        c = self.center
        return (
            c + u * hl + v * hw,
            c + u * hl - v * hw,
            c - u * hl - v * hw,
            c - u * hl + v * hw,
        )

    def expanded(self, d: float) -> "OBB":
        """各向外扩 d 米（d 可为负，表示收缩）。"""
        return OBB(self.center, self.heading, self.half_len + d, self.half_wid + d)


def _project(points: Sequence[Vec2], axis: Vec2) -> Tuple[float, float]:
    vals = [p.dot(axis) for p in points]
    return min(vals), max(vals)


def obb_overlap(a: OBB, b: OBB, tol: float = 0.0) -> bool:
    """分离轴定理（SAT）判断两个 OBB 是否重叠。

    tol > 0 时两包围盒各向外扩 tol 米，即"间距小于 2*tol 也判为接触"，
    用于把毫米级最小净距纳入判定；tol < 0 时各收缩 |tol| 米。
    """
    if tol != 0.0:
        a = a.expanded(tol)
        b = b.expanded(tol)
    pa, pb = a.corners(), b.corners()
    for axis in (*a.axes(), *b.axes()):
        amin, amax = _project(pa, axis)
        bmin, bmax = _project(pb, axis)
        if amax < bmin or bmax < amin:
            return False
    return True


def obb_min_gap(a: OBB, b: OBB) -> float:
    """两个 OBB 的近似最小间距（重叠时返回负数，量级为穿透深度估计）。"""
    pa, pb = a.corners(), b.corners()
    max_sep = -math.inf
    for axis in (*a.axes(), *b.axes()):
        amin, amax = _project(pa, axis)
        bmin, bmax = _project(pb, axis)
        sep = max(bmin - amax, amin - bmax)
        max_sep = max(max_sep, sep)
    return max_sep


def point_segment_distance(p: Vec2, a: Vec2, b: Vec2) -> float:
    """点到线段的最短距离。"""
    ab = b - a
    denom = ab.norm2
    if denom < 1e-12:
        return (p - a).norm
    t = (p - a).dot(ab) / denom
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (p - (a + ab * t)).norm


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


class SimClock:
    """以整数微秒推进的仿真时钟。

    使用整数累加而非 `t += dt`，可彻底消除浮点累积误差：
    无论仿真运行多久，第 n 步的时刻都精确等于 n * dt_us。
    """

    __slots__ = ("dt_us", "t_us", "steps")

    def __init__(self, dt_s: float) -> None:
        if dt_s <= 0:
            raise ValueError("dt 必须为正数")
        self.dt_us = int(round(dt_s / US))
        if self.dt_us <= 0:
            raise ValueError("dt 过小，低于 1 微秒分辨率")
        self.t_us = 0
        self.steps = 0

    def tick(self) -> int:
        self.t_us += self.dt_us
        self.steps += 1
        return self.t_us

    @property
    def t(self) -> float:
        """当前仿真时刻（秒）。"""
        return self.t_us * US

    @property
    def dt(self) -> float:
        return self.dt_us * US

    def __repr__(self) -> str:  # pragma: no cover
        return f"SimClock(t={self.t:.3f}s, dt={self.dt*1000:.3f}ms, steps={self.steps})"
