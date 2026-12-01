"""真实轨迹数据接口（NGSIM / HighD，v0.2）。

v0.1 的风险标签完全来自仿真自身，属于"自洽闭环"。本模块提供真实轨迹
的读取与字段映射，使标定与验证可以作用在真实数据上：

    NGSIM (US-101 / I-80，美国 FWS 数据，英制单位)
    HighD  (德国高速公路无人机数据，公制单位)

说明
----
1. 受数据许可限制，**本仓库不分发任何真实数据集**，需用户自行从官方渠道下载；
2. 读取后统一转换为 `roadsafe` 的轨迹列格式（见 `to_trajectory`），
   可直接送入 `dataset.build_dataset` 做风险预测评估，或送入
   `calibration.calibrate_idm` 做 IDM 标定；
3. 字段映射为常见公开版本，若你的数据版本列名不同，可自行传入 `mapping`。

NGSIM 下载：https://data.transportation.gov/  （Next Generation Simulation）
HighD 下载：https://www.highd-dataset.com/
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .safety import drac as calc_drac
from .safety import risk_score, ttc as calc_ttc

FT = 0.3048  # 英尺 -> 米

# 统一轨迹列（与 engine.COLUMNS 保持一致）
UNIFIED_COLUMNS = [
    "t", "vid", "type", "lane", "s", "x", "y",
    "v", "a", "gap", "rel_v", "ttc", "drac", "risk", "lat",
    "kind", "heading",
]

NGSIM_MAPPING = {
    "time": "Global_Time",       # ms
    "vid": "Vehicle_ID",
    "frame": "Frame_ID",
    "x": "Local_X",              # ft, 横向
    "y": "Local_Y",              # ft, 纵向
    "v": "v_Vel",                # ft/s
    "a": "v_Acc",                # ft/s^2
    "lane": "Lane_ID",
    "preceding": "Preceding",
    "gap": "Space_Headway",      # ft, 车头间距
}

HIGHD_MAPPING = {
    "frame": "frame",
    "vid": "id",
    "x": "x",                   # m, 纵向（HighD 坐标轴与 NGSIM 不同）
    "y": "y",                   # m, 横向
    "vx": "xVelocity",
    "vy": "yVelocity",
    "a": "xAcceleration",
    "preceding": "precedingId",
    "gap": "dhw",               # m, 车头间距
    "lane": "laneId",
    "length": "height",         # HighD: height 为车长
}


def _rows(path: str | Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _f(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    raw = row.get(key, "")
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _obs(arrays: Dict[str, list]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in arrays.items()}


def load_ngsim(path: str | Path, mapping: Optional[Dict[str, str]] = None) -> Dict[str, np.ndarray]:
    """读取 NGSIM CSV（英制单位自动换算为米/秒）。"""
    m = {**NGSIM_MAPPING, **(mapping or {})}
    rows = _rows(path)
    if not rows:
        raise ValueError("NGSIM 文件为空")
    # 先建立 (frame, vid) -> 速度 映射，用于计算相对速度
    speed_by = {}
    for r in rows:
        speed_by[(r.get(m["frame"], ""), r.get(m["vid"], ""))] = _f(r, m["v"]) * FT

    arrays = {k: [] for k in ("t", "vid", "x", "y", "v", "a", "gap", "rel_v", "lane")}
    for r in rows:
        vid = _f(r, m["vid"])
        frame = r.get(m["frame"], "")
        v_ms = _f(r, m["v"]) * FT
        prec = r.get(m["preceding"], "")
        v_prec = speed_by.get((frame, prec), v_ms) if prec not in ("", "0", None) else v_ms
        gap_ft = _f(r, m["gap"])
        # Space_Headway 为前车车头到本车车头，减去约 4.8 m 车长得到净间距
        gap_m = max(gap_ft * FT - 4.8, 0.1) if gap_ft > 0 else 100.0
        arrays["t"].append(_f(r, m["time"]) / 1000.0)
        arrays["vid"].append(int(vid))
        arrays["x"].append(_f(r, m["y"]) * FT)   # 纵向
        arrays["y"].append(_f(r, m["x"]) * FT)   # 横向
        arrays["v"].append(v_ms)
        arrays["a"].append(_f(r, m["a"]) * FT)
        arrays["gap"].append(gap_m)
        arrays["rel_v"].append(v_ms - v_prec)
        arrays["lane"].append(int(_f(r, m["lane"])))
    return _obs(arrays)


def load_highd(path: str | Path, mapping: Optional[Dict[str, str]] = None) -> Dict[str, np.ndarray]:
    """读取 HighD 的 `*_tracks.csv`（公制单位）。"""
    m = {**HIGHD_MAPPING, **(mapping or {})}
    rows = _rows(path)
    if not rows:
        raise ValueError("HighD 文件为空")
    speed_by = {}
    length_by = {}
    for r in rows:
        key = (r.get(m["frame"], ""), r.get(m["vid"], ""))
        speed_by[key] = _f(r, m["vx"])
        length_by[key] = _f(r, m["length"], 4.5)
    fps = 25.0
    arrays = {k: [] for k in ("t", "vid", "x", "y", "v", "a", "gap", "rel_v", "lane")}
    for r in rows:
        key = (r.get(m["frame"], ""), r.get(m["vid"], ""))
        frame = _f(r, m["frame"])
        vx, vy = _f(r, m["vx"]), _f(r, m["vy"])
        v = math.hypot(vx, vy)
        prec = r.get(m["preceding"], "")
        prec_key = (r.get(m["frame"], ""), prec)
        v_prec = speed_by.get(prec_key, v) if prec not in ("", "0", None) else v
        dhw = _f(r, m["gap"])
        gap = max(dhw - length_by.get(prec_key, 4.5), 0.1) if dhw > 0 else 100.0
        arrays["t"].append(frame / fps)
        arrays["vid"].append(int(_f(r, m["vid"])))
        arrays["x"].append(_f(r, m["x"]))
        arrays["y"].append(_f(r, m["y"]))
        arrays["v"].append(v)
        arrays["a"].append(_f(r, m["a"]))
        arrays["gap"].append(gap)
        arrays["rel_v"].append(v - v_prec)
        arrays["lane"].append(int(_f(r, m["lane"])))
    return _obs(arrays)


def load_real_trajectory(path: str | Path) -> Dict[str, np.ndarray]:
    """根据文件名自动选择 NGSIM / HighD 读取器。"""
    name = Path(path).name.lower()
    if "highd" in name or "tracks" in name:
        return load_highd(path)
    return load_ngsim(path)


def validate(obs: Dict[str, np.ndarray]) -> Dict[str, object]:
    """基本合法性检查，返回统计信息。"""
    required = ("t", "vid", "v", "gap")
    for key in required:
        if key not in obs or len(obs[key]) == 0:
            raise ValueError(f"缺少必要字段或数据为空: {key}")
    n = len(obs["t"])
    finite = np.ones(n, dtype=bool)
    for key in ("t", "v", "gap", "rel_v"):
        if key in obs:
            finite &= np.isfinite(obs[key])
    return {
        "rows": int(n),
        "vehicles": int(len(np.unique(obs["vid"]))),
        "finite_ratio": round(float(finite.mean()), 4),
        "t_min": round(float(np.min(obs["t"])), 3),
        "t_max": round(float(np.max(obs["t"])), 3),
    }


def to_trajectory(obs: Dict[str, np.ndarray]) -> tuple:
    """把真实观测转换为 `roadsafe` 统一轨迹数组 + 列名。

    缺失的 TTC / DRAC / 风险值由 gap 与相对速度按 `safety.py` 的定义补齐，
    因此可直接用于 `dataset.build_dataset` 与规则基线评估。
    """
    n = len(obs["t"])
    v = np.asarray(obs["v"], dtype=np.float64)
    gap = np.asarray(obs["gap"], dtype=np.float64)
    rel_v = np.asarray(obs.get("rel_v", np.zeros(n)), dtype=np.float64)
    t = np.asarray(obs["t"], dtype=np.float64)
    vid = np.asarray(obs["vid"], dtype=np.float64)
    x = np.asarray(obs.get("x", np.zeros(n)), dtype=np.float64)
    y = np.asarray(obs.get("y", np.zeros(n)), dtype=np.float64)
    a = np.asarray(obs.get("a", np.zeros(n)), dtype=np.float64)
    lane = np.asarray(obs.get("lane", np.zeros(n)), dtype=np.float64)

    ttc = np.array([calc_ttc(g, vi, vi - dvi) for g, vi, dvi in zip(gap, v, rel_v)])
    drac = np.array([calc_drac(g, vi, vi - dvi) for g, vi, dvi in zip(gap, v, rel_v)])
    ttc_cap = np.where(np.isfinite(ttc), np.minimum(ttc, 1e4), 1e4)
    risk = np.array([risk_score(ti, di, gi) for ti, di, gi in zip(ttc, drac, gap)])

    arr = np.column_stack([
        t, vid, np.zeros(n), lane, x, x, y,
        v, a, gap, rel_v, ttc_cap, drac, risk, np.zeros(n),
        np.zeros(n),               # kind: 真实数据均为机动车
        np.zeros(n),               # heading: 单一方向，按 0 处理
    ]).astype(np.float64)
    return arr, list(UNIFIED_COLUMNS)
