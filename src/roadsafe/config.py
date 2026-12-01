"""仿真配置。

配置使用纯 JSON，避免引入 PyYAML 依赖；所有字段都有安全默认值，
`python -m roadsafe.cli simulate` 不带参数也能跑通。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict


@dataclass
class SimConfig:
    # ---- 时间 ----
    duration: float = 120.0          # 仿真总时长（秒）
    dt: float = 0.01                 # 积分步长（秒）；设为 0.001 即 1 ms 高精度模式
    record_every: int = 10           # 每多少个仿真步记录一帧（10 步 @0.01s = 100 Hz）

    # ---- 路网 ----
    road_length: float = 1000.0      # 路段长度（米）
    lanes_per_direction: int = 2     # 单向车道数
    lane_width: float = 3.5          # 车道宽度（米）
    speed_limit: float = 16.7        # 限速（米/秒，约 60 km/h）

    # ---- 需求 ----
    seed: int = 2026
    spawn_headway: float = 5.0       # 平均发车间隔（秒，每个方向）
    car_ratio: float = 0.70
    truck_ratio: float = 0.12
    ebike_ratio: float = 0.18

    # ---- 行为 ----
    lane_change: bool = True
    lane_change_prob: float = 0.18   # 每车每秒发起换道的概率
    lane_change_cooldown: float = 6.0
    # 连续换道轨迹：v0.3 起用五次多项式最小 jerk 剖面，
    # 由横向加速度、横向 jerk 与最大航向角反解换道时长。
    lane_change_lateral_speed: float = 1.5   # 兼容旧版线性横移的横向速度（米/秒）
    lane_change_min_duration: float = 1.0    # 换道最短持续时间（秒），防止过短轨迹
    two_dof_lane_change: bool = True         # True 时启用连续横向轨迹与航向角
    lane_change_max_a_lat: float = 1.5       # 允许的最大横向加速度（米/秒^2）
    lane_change_max_jerk: float = 1.5        # 允许的最大横向 jerk（米/秒^3）
    lane_change_max_heading: float = 12.0    # 换道中相对车道轴线的最大航向角（度）

    # ---- 施工区瓶颈（生成强制换道与冲突） ----
    workzone: bool = True
    workzone_start: float = 520.0    # 施工区起点（米）
    workzone_length: float = 180.0   # 施工区长度（米）
    workzone_warn: float = 140.0     # 提前多少米开始强制换道

    # ---- 驾驶员行为扰动 ----
    distraction_rate: float = 0.012  # 兼容旧版：每车每秒发生"分心急刹"的概率
    distraction_decel: float = 3.5   # 分心时的制动减速度（m/s^2）
    # 驾驶员状态机（v0.2）：normal / distracted / fatigued，
    # 以指数等待时间切换状态，反应时间服从对数正态分布。
    driver_model: bool = True
    rt_median: float = 1.1           # 反应时间中位数（秒）
    rt_sigma: float = 0.28           # 反应时间对数标准差
    fatigue_factor: float = 1.35     # 疲劳驾驶反应时间放大倍数
    distracted_prob: float = 0.008   # 正常 -> 分心 的每秒转移概率
    fatigued_prob: float = 0.003     # 正常 -> 疲劳 的每秒转移概率
    distracted_duration: float = 4.5 # 分心状态平均持续时间（秒）
    fatigued_duration: float = 14.0  # 疲劳状态平均持续时间（秒）

    # ---- 信号交叉口 + 行人过街 + 转向（v0.3 四相位） ----
    intersection: bool = True
    intersection_x: float = 300.0    # 交叉口/行人过街中心 x（米）
    crosswalk_width: float = 6.0     # 人行横道宽度（米）
    signal_green: float = 22.0       # 东西直行绿灯时长（秒）
    signal_yellow: float = 3.0       # 东西直行黄灯时长（秒）
    signal_all_red: float = 2.0      # 全红清空时长（秒）
    signal_left: float = 8.0         # 东西受保护左转绿灯时长（秒）
    signal_left_yellow: float = 3.0  # 东西左转黄灯时长（秒）
    signal_ns: float = 10.0          # 南北直行绿灯时长（秒）
    signal_ns_yellow: float = 3.0    # 南北直行黄灯时长（秒）
    signal_walk: float = 12.0        # 行人绿灯时长（秒）
    signal_flash: float = 3.0        # 行人闪绿/清空时长（秒）
    pedestrian_flow: float = 2.0     # 行人到达强度（人/秒，行人相位内）
    pedestrian_speed: float = 1.25   # 行人过街速度（米/秒）
    pet_threshold: float = 3.0       # PET 冲突阈值（秒）
    left_turn_ratio: float = 0.30    # 内侧车道车辆左转比例
    turn_intent_distance: float = 120.0  # 距停止线多远内一次性决定左转意图（米）
    turn_radius: float = 7.0         # 左转圆弧半径（米）
    cross_length: float = 200.0      # 南北向引道长度（米）
    ns_spawn_headway: float = 12.0   # 南北向平均发车间隔（秒）

    # ---- 安全评价 ----
    ttc_threshold: float = 1.5       # TTC 冲突阈值（秒）
    drac_threshold: float = 3.0      # DRAC 冲突阈值（米/秒^2）
    collision_tol: float = 0.001     # 碰撞检测容差（米），默认 1 mm

    # ---- 预测 ----
    window: int = 32                 # Transformer 输入窗口长度（步）
    horizon: int = 200               # 预测提前量（步），@0.01s 即 2 秒
    neighbor_k: int = 4              # 交互图：每辆车取最近 K 个同向邻居

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "SimConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"未知配置项: {sorted(unknown)}")
        return cls(**data)

    def validate(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt 必须为正")
        if self.duration <= 0:
            raise ValueError("duration 必须为正")
        if self.record_every < 1:
            raise ValueError("record_every 必须 >= 1")
        total = self.car_ratio + self.truck_ratio + self.ebike_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"车型比例之和必须为 1，当前为 {total}")
        if self.lanes_per_direction < 1:
            raise ValueError("lanes_per_direction 至少为 1")
        if self.lane_change_lateral_speed <= 0:
            raise ValueError("lane_change_lateral_speed 必须为正")
        if self.lane_change_max_a_lat <= 0 or self.lane_change_max_jerk <= 0:
            raise ValueError("换道横向加速度/jerk 约束必须为正")
        if not (0.0 < self.lane_change_max_heading < 90.0):
            raise ValueError("lane_change_max_heading 必须在 (0, 90) 度")
        if not (0.0 <= self.left_turn_ratio <= 1.0):
            raise ValueError("left_turn_ratio 必须在 [0,1]")
        if self.turn_radius <= 0 or self.cross_length <= 0:
            raise ValueError("turn_radius / cross_length 必须为正")
        if not (0.0 <= self.distracted_prob <= 1.0) or not (0.0 <= self.fatigued_prob <= 1.0):
            raise ValueError("驾驶员状态转移概率必须在 [0,1]")
        if self.rt_median <= 0 or self.rt_sigma < 0:
            raise ValueError("反应时间分布参数非法")
        if self.intersection:
            if not (0.0 < self.intersection_x < self.road_length):
                raise ValueError("intersection_x 必须落在路段内部")
            if self.crosswalk_width <= 0 or self.pedestrian_speed <= 0:
                raise ValueError("人行横道宽度与行人速度必须为正")
            if min(self.signal_green, self.signal_yellow, self.signal_all_red,
                   self.signal_left, self.signal_left_yellow, self.signal_ns,
                   self.signal_ns_yellow, self.signal_walk, self.signal_flash) < 0:
                raise ValueError("信号相位时长不能为负")
        if self.neighbor_k < 0:
            raise ValueError("neighbor_k 不能为负")
