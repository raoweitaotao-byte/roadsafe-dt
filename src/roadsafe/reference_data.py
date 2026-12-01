"""自包含参考轨迹生成（v0.3）。

真实 NGSIM / HighD 需要注册、接受许可并下载数百 MB 数据，离线环境无法复现。
为了让"真实轨迹 -> 标定 / 数据集"这条链路**在没有外网时也能被验证**，
本模块按公开文献中的宏观交通统计生成一段**合成参考轨迹**：

    - 3 车道、限速约 80 km/h 的城市快速路；
    - 期望速度 18~24 m/s，车头时距约 1.2 s，初始车头间距 30~45 m；
    - 用 IDM 生成跟驰轨迹，采样频率 10 Hz。

数据被明确标注为 `synthetic-reference`，**不是实测数据**，
只用于验证接口与标定流程的可复现性；真实精度评估仍需 NGSIM / HighD。
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np


def generate_reference_observations(
    seed: int = 7,
    duration: float = 40.0,
    fps: float = 10.0,
    lanes: int = 3,
    length: float = 600.0,
) -> Dict[str, np.ndarray]:
    """生成符合公开统计特征的合成参考轨迹（字段与 NGSIM 读取器一致）。"""
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration * fps))
    dt = 1.0 / fps
    lane_width = 3.5

    # 每车道若干车，环形排列，保证车头间距稳定
    vehicles = []  # (lane, x0, v0, length)
    for lane in range(lanes):
        spacing = rng.uniform(30.0, 45.0)
        x = rng.uniform(0.0, spacing)
        while x < length:
            length_m = 4.6 if rng.random() < 0.85 else 9.6
            vehicles.append((lane, x, float(rng.uniform(18.0, 24.0)), length_m))
            x += spacing
            spacing = max(25.0, spacing * rng.uniform(0.9, 1.15))

    n = len(vehicles)
    pos = np.array([v[1] for v in vehicles], dtype=np.float64)
    vel = np.array([v[2] for v in vehicles], dtype=np.float64)
    des = vel.copy()
    lane = np.array([v[0] for v in vehicles], dtype=np.int64)
    length_m = np.array([v[3] for v in vehicles], dtype=np.float64)

    out = {k: [] for k in ("t", "vid", "x", "y", "v", "a", "gap", "rel_v", "lane")}
    a_max, b_comf, s0, headway = 2.6, 2.2, 1.5, 1.2

    for step in range(n_steps):
        t = step * dt
        # 环形车道上每车道按位置排序，取前车
        gap = np.full(n, math.inf)
        rel_v = np.zeros(n)
        for ln in range(lanes):
            idx = np.flatnonzero(lane == ln)
            if len(idx) == 0:
                continue
            order = idx[np.argsort(pos[idx])]
            for k, i in enumerate(order):
                j = order[(k + 1) % len(order)]
                d = (pos[j] - pos[i]) % length
                gap[i] = d - (length_m[i] + length_m[j]) / 2.0
                rel_v[i] = vel[i] - vel[j]

        free = 1.0 - (vel / des) ** 4
        s_star = s0 + np.maximum(
            0.0, vel * headway + vel * rel_v / (2.0 * math.sqrt(a_max * b_comf))
        )
        interact = (s_star / np.maximum(gap, 0.05)) ** 2
        acc = np.clip(a_max * (free - interact), -6.0, a_max)
        vel = np.maximum(0.0, vel + acc * dt)
        pos = (pos + vel * dt) % length

        out["t"].append(np.full(n, t))
        out["vid"].append(np.arange(n, dtype=np.float64))
        out["x"].append(pos.copy())
        out["y"].append(lane * lane_width + lane_width / 2.0)
        out["v"].append(vel.copy())
        out["a"].append(acc.copy())
        out["gap"].append(np.minimum(gap, 100.0))
        out["rel_v"].append(rel_v.copy())
        out["lane"].append(lane.astype(np.float64))

    return {k: np.concatenate(v) for k, v in out.items()}
