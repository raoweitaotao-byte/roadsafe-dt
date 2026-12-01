"""最优换道横向轨迹（五次多项式最小 jerk，v0.3）。

v0.2 用余弦缓动近似换道横移：起止横向速度、加速度虽然连续，但**横向 jerk
不是最优的**，也没有把横向加速度、jerk 与航向角约束显式写进时长选择。

本模块把换道横移建成一个**两点边值问题**：

    y(0) = D,  y'(0) = 0,  y''(0) = 0
    y(T) = 0,  y'(T) = 0,  y''(T) = 0

其中 D 为换道开始时相对目标车道中心的横向偏移。满足 6 个边界条件的
最低次多项式是**五次多项式**，也是经典的 minimal-jerk 轨迹：

    y(t) = D * (1 - 10p^3 + 15p^4 - 6p^5),   p = t / T

其解析极值（对 p 求导可得）为：

    max|y''(t)| = 5.7735 * |D| / T^2      （横向加速度）
    max|y'''(t)| = 60     * |D| / T^3     （横向 jerk）
    max|y'(t)|  = 1.875  * |D| / T        （横向速度）

据此反解满足约束的最短时长：

    T >= sqrt(5.7735 |D| / a_lat_max)
    T >= cbrt(60 |D| / jerk_max)
    T >= 1.875 |D| / (v * tan(theta_max))   （限制换道航向角）

第三条把**车速**纳入：低速时同样的横向位移会带来更大的航向角，
因此需要更长的换道时间；高速时航向角约束自动放松，加速度约束主导。

轨迹曲率按平面曲线计算：

    kappa(t) = v |y''| / (v^2 + y'^2)^{3/2}

在约束满足时可证明向心加速度 a_lat = v^2 * kappa <= a_lat_max。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# 五次多项式极值常数（由解析式精确求得，非拟合）
_PEAK_ACC = 5.7735   # max|f''| / (D/T^2)
_PEAK_JERK = 60.0    # max|f'''| / (D/T^3)
_PEAK_VEL = 1.875    # max|f'| / (D/T)


@dataclass(frozen=True)
class LaneChangePlan:
    """一次换道的横向轨迹参数。"""

    offset: float        # 初始横向偏移（米，带符号）
    duration: float      # 换道时长（秒）
    a_lat_peak: float    # 横向加速度峰值（米/秒^2）
    jerk_peak: float     # 横向 jerk 峰值（米/秒^3）
    heading_peak: float  # 航向角峰值（弧度）


def quintic(offset: float, duration: float, t: float) -> tuple:
    """返回换道过程中的 (横向偏移, 横向速度, 横向加速度)。

    offset 为 t=0 时的横向偏移，t=duration 时归零。
    """
    if duration <= 0.0:
        return 0.0, 0.0, 0.0
    p = min(max(t / duration, 0.0), 1.0)
    # f(p) = 1 - 10p^3 + 15p^4 - 6p^5， f(0)=1, f(1)=0
    f = 1.0 - 10.0 * p ** 3 + 15.0 * p ** 4 - 6.0 * p ** 5
    fp = -30.0 * p ** 2 + 60.0 * p ** 3 - 30.0 * p ** 4
    fpp = -60.0 * p + 180.0 * p ** 2 - 120.0 * p ** 3
    y = offset * f
    ydot = offset * fp / duration
    yddot = offset * fpp / (duration * duration)
    return y, ydot, yddot


def plan_lane_change(
    offset: float,
    speed: float,
    a_lat_max: float = 1.5,
    jerk_max: float = 1.5,
    heading_max: float = math.radians(12.0),
    min_duration: float = 1.0,
) -> LaneChangePlan:
    """根据横向加速度/jerk/航向角约束反解换道时长。

    speed <= 0 时航向角约束退化为无穷（不做限制），避免除零。
    """
    d = abs(offset)
    if d < 1e-9:
        return LaneChangePlan(0.0, 0.0, 0.0, 0.0, 0.0)

    a_lat_max = max(a_lat_max, 1e-6)
    jerk_max = max(jerk_max, 1e-6)
    t_acc = math.sqrt(_PEAK_ACC * d / a_lat_max)
    t_jerk = (_PEAK_JERK * d / jerk_max) ** (1.0 / 3.0)

    tan_h = math.tan(max(heading_max, 1e-3))
    t_head = _PEAK_VEL * d / (speed * tan_h) if speed > 0.1 else 0.0

    duration = max(t_acc, t_jerk, t_head, min_duration)
    a_peak = _PEAK_ACC * d / (duration * duration)
    j_peak = _PEAK_JERK * d / (duration ** 3)
    h_peak = math.atan2(_PEAK_VEL * d / duration, max(speed, 1e-3))
    return LaneChangePlan(float(offset), duration, a_peak, j_peak, h_peak)


def curvature(lateral_vel: float, lateral_acc: float, speed: float) -> float:
    """平面轨迹曲率 kappa = v|y''| / (v^2 + y'^2)^{3/2}。"""
    v = max(speed, 1e-6)
    denom = (v * v + lateral_vel * lateral_vel) ** 1.5
    if denom < 1e-12:
        return 0.0
    return v * abs(lateral_acc) / denom
