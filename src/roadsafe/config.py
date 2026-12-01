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
    spawn_headway: float = 2.0       # 平均发车间隔（秒）
    car_ratio: float = 0.70
    truck_ratio: float = 0.12
    ebike_ratio: float = 0.18

    # ---- 行为 ----
    lane_change: bool = True
    lane_change_prob: float = 0.18   # 每车每秒发起换道的概率
    lane_change_cooldown: float = 6.0

    # ---- 施工区瓶颈（生成强制换道与冲突） ----
    workzone: bool = True
    workzone_start: float = 520.0    # 施工区起点（米）
    workzone_length: float = 180.0   # 施工区长度（米）
    workzone_warn: float = 140.0     # 提前多少米开始强制换道

    # ---- 驾驶员行为扰动 ----
    distraction_rate: float = 0.012  # 每车每秒发生"分心急刹"的概率
    distraction_decel: float = 3.5   # 分心时的制动减速度（m/s^2）

    # ---- 安全评价 ----
    ttc_threshold: float = 1.5       # TTC 冲突阈值（秒）
    drac_threshold: float = 3.0      # DRAC 冲突阈值（米/秒^2）
    collision_tol: float = 0.001     # 碰撞检测容差（米），默认 1 mm

    # ---- 预测 ----
    window: int = 32                 # Transformer 输入窗口长度（步）
    horizon: int = 200               # 预测提前量（步），@0.01s 即 2 秒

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
