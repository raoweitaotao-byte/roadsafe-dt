"""纵向跟驰与横向换道模型。

跟驰采用 **IDM（Intelligent Driver Model）**，参数来自 Treiber & Kesting
的经典设定，具有以下性质，便于写进论文/简历：

    dv/dt = a_max * [1 - (v/v0)^delta - (s*/s)^2]
    s*    = s0 + v*T + v*Δv / (2*sqrt(a_max*b))

其中 Δv = v - v_lead（接近前车时为正），s 为净车头间距。
IDM 天然无碰撞倾向，且能复现"拥堵波"，是微观交通仿真的事实标准。

换道采用 **MOBIL 的思想简化版**：
    - 只有当本车道被压制（gap 小且速度低于期望）时才考虑换道；
    - 目标车道需同时满足"前向安全间隙"和"后向安全间隙"；
    - 用概率触发，避免所有车同时换道造成震荡。
"""

from __future__ import annotations

import math
import random
from typing import Optional

from .vehicle import Vehicle


def idm_accel(
    v: float,
    v0: float,
    gap: float,
    dv: float,
    a_max: float,
    b_comf: float,
    s0: float,
    headway: float,
) -> float:
    """IDM 加速度。

    v      当前速度（m/s）
    v0     期望速度（m/s）
    gap    净车头间距（m），无前车时传 math.inf
    dv     与前车速度差 v - v_lead（m/s）
    """
    free = 1.0 - (v / v0) ** 4 if v0 > 0 else 1.0
    if math.isinf(gap) or gap > 500.0:
        return a_max * free

    gap = max(gap, 0.05)
    s_star = s0 + max(0.0, v * headway + v * dv / (2.0 * math.sqrt(a_max * b_comf)))
    interact = (s_star / gap) ** 2
    return a_max * (free - interact)


def clamp_accel(a: float, veh: Vehicle) -> float:
    p = veh.props
    return max(-p.max_decel, min(p.max_accel, a))


def lane_change_decision(
    veh: Vehicle,
    road,
    lane_vehicles: dict,
    rng: random.Random,
    cooldown: float,
    prob: float,
    dt: float,
    mandatory: bool = False,
    closed_lanes: frozenset = frozenset(),
) -> Optional[int]:
    """判断是否换道，返回目标车道编号或 None。

    lane_vehicles: {lane_index: [Vehicle, ...]}，已按 s 降序排列。
    mandatory    : 施工区临近时为 True，必须让出被封闭车道，
                   此时放宽"当前车道是否憋屈"的判据并提高触发概率，
                   但**安全间隙判据一项都不放宽**。
    closed_lanes : 被封闭的车道集合，不能作为换道目标。
    """
    if veh.cooldown > 0 or abs(veh.lat) > 0.05:
        return None

    if mandatory:
        if rng.random() > min(prob * 4.0 * dt, 0.35):
            return None
    else:
        if veh.gap > 30.0 and veh.v > 0.85 * veh.desired_speed:
            return None  # 当前车道并不憋屈，没必要换
        if rng.random() > prob * dt:
            return None

    candidates = [c for c in road.adjacent(veh.lane) if c not in closed_lanes]
    if not candidates:
        return None

    # 非机动车不允许进入内侧车道
    if veh.vtype == "ebike":
        candidates = [c for c in candidates if road.is_slow_lane(c)]
        if not candidates:
            return None

    min_accept = 8.0 if mandatory else 10.0
    cur_acc = idm_accel(
        veh.v, veh.desired_speed, veh.gap, veh.rel_v,
        veh.props.max_accel, veh.props.comf_decel,
        veh.props.min_gap, veh.props.headway,
    )

    best, best_gain = None, (0.05 if mandatory else 0.25)
    for tgt in candidates:
        peers = lane_vehicles.get(tgt, [])
        lead_gap, lead_v, _ = _gap_ahead(veh, peers)
        rear_gap, rear_v, rear = _gap_behind(veh, peers)
        if lead_gap < min_accept or rear_gap < min_accept:
            continue

        # 前向安全：必须能在撞上前车之前把速度降到前车速度
        if math.isfinite(lead_gap) and lead_v < veh.v:
            d_req = ((veh.v ** 2 - lead_v ** 2) / (2.0 * veh.props.max_decel)
                     + veh.props.min_gap + 1.5)
            if lead_gap < d_req:
                continue

        # 后向安全：后车必须能舒适地降到本车速度
        if math.isfinite(rear_gap) and rear is not None and rear_v > veh.v:
            d_req = ((rear_v ** 2 - veh.v ** 2) / (2.0 * rear.props.max_decel)
                     + rear.props.min_gap + 1.5)
            if rear_gap < d_req:
                continue
            rear_need = (rear_v - veh.v) ** 2 / (2.0 * max(rear_gap - 2.0, 1.0))
            if rear_need > 3.0:
                continue

        new_acc = idm_accel(
            veh.v, veh.desired_speed, lead_gap, veh.v - lead_v,
            veh.props.max_accel, veh.props.comf_decel,
            veh.props.min_gap, veh.props.headway,
        )
        gain = new_acc - cur_acc
        if gain > best_gain:
            best, best_gain = tgt, gain
    return best


def _gap_ahead(veh: Vehicle, peers: list) -> tuple:
    """返回 (前向净间距, 前车速度, 前车)。peers 按 s 降序。

    必须**从列表末尾往前扫**：peers 是降序的，末尾是最靠近的车，
    只有反向遍历才能取到"最近的前车"而不是"车道最前方那辆"。
    """
    for other in reversed(peers):
        if other.s > veh.s + 1e-9:
            gap = other.s - veh.s - (other.length + veh.length) / 2.0
            return max(gap, 0.0), other.v, other
    return math.inf, math.inf, None


def _gap_behind(veh: Vehicle, peers: list) -> tuple:
    """返回 (后向净间距, 后车速度, 后车)。peers 需按 s 降序。"""
    for other in peers:
        if other.s < veh.s - 1e-9:
            gap = veh.s - other.s - (other.length + veh.length) / 2.0
            return max(gap, 0.0), other.v, other
    return math.inf, math.inf, None
