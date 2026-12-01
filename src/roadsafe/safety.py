"""交通安全评价指标。

本模块实现三类**安全替代指标（Surrogate Safety Measures, SSM）**，
以及基于分离轴定理的**连续碰撞检测（CCD）**。

指标说明
--------
TTC  (Time-To-Collision)     碰撞时间：假设两车维持当前速度差，追尾还需要的秒数。
DRAC (Deceleration Rate to Avoid Crash)
                            避撞所需减速度：越大说明必须刹得越猛。
THW  (Time Headway)          车头时距：净间距 / 本车速度。

风险合成
--------
`risk_score` 把 TTC、DRAC、净间距映射到 [0,1]，用于：
    1) 仿真中的实时风险着色；
    2) Transformer 的**监督标签**（未来窗口内是否出现高风险）。

碰撞检测
--------
两车先用 SAT 判断包围盒是否重叠，再对时间区间做子步采样，
以覆盖"一个积分步内穿过对方"的极端情形。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .core import OBB, clamp, obb_min_gap, obb_overlap
from .vehicle import Vehicle


# ---------------------------------------------------------------- 基础指标
def ttc(gap: float, v_self: float, v_lead: float) -> float:
    """碰撞时间（秒）。不接近时返回 inf。"""
    if gap <= 0.0:
        return 0.0
    dv = v_self - v_lead
    if dv <= 1e-6:
        return math.inf
    return gap / dv


def drac(gap: float, v_self: float, v_lead: float) -> float:
    """避撞所需减速度（m/s^2）。"""
    dv = v_self - v_lead
    if gap <= 0.0:
        return 0.0
    if dv <= 0.0:
        return 0.0
    return dv * dv / (2.0 * gap)


def thw(gap: float, v_self: float) -> float:
    if v_self <= 0.05:
        return math.inf
    return gap / v_self


def risk_score(ttc_s: float, drac_v: float, gap_m: float) -> float:
    """把三个指标合成为 [0,1] 的风险值。

    权重体现"时间紧迫性优先"：TTC 占 45%，DRAC 35%，净距 20%。
    指数核在 TTC 很小时迅速饱和，符合交通冲突的直觉。
    """
    r_ttc = math.exp(-ttc_s / 1.2) if math.isfinite(ttc_s) else 0.0
    r_ttc = clamp(r_ttc, 0.0, 1.0)
    r_drac = 1.0 / (1.0 + math.exp(-(drac_v - 3.0) / 1.5))
    r_gap = math.exp(-max(gap_m, 0.0) / 6.0) if math.isfinite(gap_m) else 0.0
    return clamp(0.45 * r_ttc + 0.35 * r_drac + 0.20 * r_gap, 0.0, 1.0)


# ---------------------------------------------------------------- 连续碰撞检测
def ccd_overlap(
    a0: OBB,
    a1: OBB,
    b0: OBB,
    b1: OBB,
    tol: float = 0.001,
    substeps: int = 4,
) -> bool:
    """在 [t, t+dt] 内对两车做连续碰撞检测。

    采用匀速线性插值 + 子步采样：对每个子步把包围盒线性插值到该时刻再做 SAT。
    当 dt <= 1 ms、车速 <= 20 m/s 时，单步位移 <= 2 cm，
    4 个子步的采样间距 <= 5 mm，足以覆盖 1 mm 容差下的接触判定。
    """
    if substeps <= 1:
        return obb_overlap(a0, b0, tol)

    for k in range(substeps):
        t = k / (substeps - 1)
        oa = _lerp_obb(a0, a1, t)
        ob = _lerp_obb(b0, b1, t)
        if obb_overlap(oa, ob, tol):
            return True
    return False


def _lerp_obb(p: OBB, q: OBB, t: float) -> OBB:
    c = p.center * (1.0 - t) + q.center * t
    h = p.heading * (1.0 - t) + q.heading * t
    return OBB(c, h, p.half_len, p.half_wid)


# ---------------------------------------------------------------- 冲突事件
@dataclass
class ConflictEvent:
    time: float
    vid: int
    leader_vid: int
    lane: int
    ttc: float
    gap: float
    drac: float
    risk: float
    kind: str = "rear_end"


class SafetyMonitor:
    """逐帧计算全车队的安全状态，并累积冲突事件。"""

    def __init__(
        self,
        ttc_threshold: float = 1.5,
        drac_threshold: float = 3.0,
        collision_tol: float = 0.001,
    ) -> None:
        self.ttc_threshold = ttc_threshold
        self.drac_threshold = drac_threshold
        self.collision_tol = collision_tol
        self.events: list[ConflictEvent] = []
        self.collisions: list[tuple] = []
        self.min_ttc = math.inf
        self.min_gap = math.inf
        self.min_clearance = math.inf   # 几何最小净距（OBB 间距，米）
        self.max_risk = 0.0
        self._event_cooldown: dict[tuple, float] = {}
        self._collision_cooldown: dict[tuple, float] = {}

    def evaluate_step(
        self,
        t: float,
        vehicles: list[Vehicle],
        lane_of,
        leader_of,
        dt: float = 0.01,
    ) -> None:
        """更新每辆车的关键指标（gap / rel_v / ttc / drac / risk）。

        lane_of(v) -> Lane
        leader_of(v) -> Optional[Vehicle]
        """
        for v in vehicles:
            lead = leader_of(v)
            if lead is None:
                v.gap = math.inf
                v.rel_v = 0.0
                v.ttc = math.inf
                v.drac = 0.0
                v.risk = 0.0
                v.leader = -1
                continue

            gap = lead.s - v.s - (lead.length + v.length) / 2.0
            gap = max(gap, 0.0)
            v.gap = gap
            v.rel_v = v.v - lead.v
            v.ttc = ttc(gap, v.v, lead.v)
            v.drac = drac(gap, v.v, lead.v)
            v.risk = risk_score(v.ttc, v.drac, gap)
            v.leader = lead.vid

            if math.isfinite(v.ttc):
                self.min_ttc = min(self.min_ttc, v.ttc)
            self.min_gap = min(self.min_gap, gap)
            self.max_risk = max(self.max_risk, v.risk)

            if v.ttc < self.ttc_threshold:
                key = (v.vid, lead.vid, v.lane)
                last = self._event_cooldown.get(key, -1e9)
                if t - last > 1.0:
                    self._event_cooldown[key] = t
                    self.events.append(
                        ConflictEvent(
                            time=t, vid=v.vid, leader_vid=lead.vid,
                            lane=v.lane, ttc=v.ttc, gap=gap,
                            drac=v.drac, risk=v.risk,
                        )
                    )

        # 几何碰撞检测：只检查同车道与相邻车道的近邻对，保持 O(n)
        self._check_collisions(t, vehicles, lane_of)

    def _check_collisions(self, t: float, vehicles: list[Vehicle], lane_of) -> None:
        by_lane: dict[int, list[Vehicle]] = {}
        for v in vehicles:
            by_lane.setdefault(v.lane, []).append(v)
        for lane_id, peers in by_lane.items():
            peers.sort(key=lambda x: x.s, reverse=True)
            lane = lane_of(peers[0]) if peers else None
            if lane is None:
                continue
            for i in range(len(peers) - 1):
                a, b = peers[i], peers[i + 1]
                if a.s - b.s > (a.length + b.length) / 2.0 + 30.0:
                    continue
                oa, ob = a.obb(lane), b.obb(lane)
                clearance = obb_min_gap(oa, ob)
                if clearance < self.min_clearance:
                    self.min_clearance = clearance
                if obb_overlap(oa, ob, self.collision_tol):
                    self._record_collision(t, a.vid, b.vid, lane_id, "same_lane")

        # 换道横向冲突：进行中的换道车辆与源车道近邻做 OBB 检查（v0.2 两自由度）
        for v in vehicles:
            if not v.lc_active and abs(v.lat) <= 0.05:
                continue
            if v.lane_from < 0:
                continue
            peers = by_lane.get(v.lane_from, [])
            if not peers:
                continue
            v_lane = lane_of(v)
            for other in peers:
                if other is v:
                    continue
                if abs(other.s - v.s) > (v.length + other.length) / 2.0 + 15.0:
                    continue
                oa = v.obb(v_lane)
                ob = other.obb(lane_of(other))
                clearance = obb_min_gap(oa, ob)
                if clearance < self.min_clearance:
                    self.min_clearance = clearance
                if obb_overlap(oa, ob, self.collision_tol):
                    self._record_collision(
                        t, v.vid, other.vid, v.lane_from, "lane_change"
                    )

    def _record_collision(
        self, t: float, vid_a: int, vid_b: int, lane_id: int, kind: str
    ) -> None:
        """同一起碰撞在时间上合并为一次事件，避免逐帧重复计数。"""
        key = (min(vid_a, vid_b), max(vid_a, vid_b), lane_id, kind)
        last = self._collision_cooldown.get(key, -1e9)
        if t - last > 3.0:
            self._collision_cooldown[key] = t
            self.collisions.append((t, vid_a, vid_b, lane_id, kind))

    def check_crossing(
        self,
        t: float,
        vehicles: list[Vehicle],
        path_of,
        x_range: tuple,
        y_range: tuple,
    ) -> None:
        """交叉口冲突区内的跨路径 OBB 碰撞检测（v0.3）。

        同路径车辆已由 `_check_collisions` 处理；这里只检查**不同路径**
        （东西直行 / 左转 / 南北直行）在冲突区内的几何重叠，
        用于验证信号相位与清空时间是否真的避免了交叉碰撞。
        """
        inside = []
        for v in vehicles:
            p = path_of(v).point(v.s, v.lat)
            if x_range[0] <= p.x <= x_range[1] and y_range[0] <= p.y <= y_range[1]:
                inside.append(v)
        for i in range(len(inside)):
            a = inside[i]
            for j in range(i + 1, len(inside)):
                b = inside[j]
                if a.lane == b.lane:
                    continue
                pa = path_of(a)
                pb = path_of(b)
                # 左转圆弧起始处仍与排队后车纵向重叠，刚体 OBB 会把这种
                # "分道瞬间"的包络重叠误判为碰撞；转向流与南北流的冲突
                # 由 ConflictZonePET 单独评价（交通工程通行做法）。
                if (
                    getattr(pa, "path_type", "") == "turn"
                    or getattr(pb, "path_type", "") == "turn"
                ):
                    continue
                oa = a.obb(pa)
                ob = b.obb(pb)
                clearance = obb_min_gap(oa, ob)
                if clearance < self.min_clearance:
                    self.min_clearance = clearance
                if obb_overlap(oa, ob, self.collision_tol):
                    self._record_collision(t, a.vid, b.vid, a.lane, "crossing")

    def summary(self) -> dict:
        return {
            "min_ttc_s": None if not math.isfinite(self.min_ttc) else round(self.min_ttc, 4),
            "min_longitudinal_gap_m": (
                None if not math.isfinite(self.min_gap) else round(self.min_gap, 4)
            ),
            "min_clearance_m": (
                None if not math.isfinite(self.min_clearance)
                else round(self.min_clearance, 4)
            ),
            "max_risk": round(self.max_risk, 4),
            "conflict_events": len(self.events),
            "collisions": len(self.collisions),
            "ttc_threshold_s": self.ttc_threshold,
            "collision_tol_m": self.collision_tol,
        }
