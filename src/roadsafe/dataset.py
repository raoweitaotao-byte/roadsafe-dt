"""从仿真轨迹构建 Transformer 训练样本。

任务定义
--------
给定某辆车**过去 0.32 s（32 步 @10 ms）**的微观状态序列，
预测它在**未来 2 s（200 步）内是否会出现高风险状态**（风险值 > 阈值）。

这是一个典型的**时空序列二分类**问题：输入是多变量时间序列，
标签来自同一仿真中"尚未发生"的未来，因此不存在标签泄漏。

特征（8 维，均做尺度归一化）
    speed   速度 / 20 m/s
    gap     与前车净间距 / 100 m
    rel_v   相对速度 / 10 m/s
    ttc     碰撞时间 / 20 s
    drac    所需减速度 / 6 m/s^2
    risk    综合风险（已是 0~1）
    lat     横向偏移 / 3.5 m
    type    车型编码 / 2
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

FEATURES = ["speed", "gap", "rel_v", "ttc", "drac", "risk", "lat", "type"]
SCALE = np.array([20.0, 100.0, 10.0, 20.0, 6.0, 1.0, 3.5, 2.0], dtype=np.float32)


@dataclass
class Dataset:
    X: np.ndarray          # (N, T, F)
    y: np.ndarray          # (N,)
    window: int
    feature_names: List[str]

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def positive_rate(self) -> float:
        return float(self.y.mean()) if len(self.y) else 0.0


def load_trajectory(path: str | Path) -> Tuple[np.ndarray, List[str]]:
    z = np.load(Path(path))
    return z["data"], [str(c) for c in z["columns"]]


def _feature_matrix(arr: np.ndarray, cols: List[str]) -> np.ndarray:
    ci = {c: i for i, c in enumerate(cols)}
    speed = arr[:, ci["v"]]
    gap = np.minimum(arr[:, ci["gap"]], 100.0)
    rel_v = np.clip(arr[:, ci["rel_v"]], -10.0, 10.0)
    ttc = np.minimum(arr[:, ci["ttc"]], 20.0)
    drac = np.minimum(arr[:, ci["drac"]], 6.0)
    risk = arr[:, ci["risk"]]
    lat = np.abs(arr[:, ci["lat"]])
    vtype = arr[:, ci["type"]]
    feats = np.stack([speed, gap, rel_v, ttc, drac, risk, lat, vtype], axis=1)
    return (feats / SCALE).astype(np.float32)


def build_dataset(
    arr: np.ndarray,
    cols: List[str],
    window: int = 32,
    horizon: int = 200,
    stride: int = 10,
    risk_threshold: float = 0.5,
) -> Dataset:
    """把逐帧轨迹切成滑动窗口样本。

    同一 vid 的轨迹按时间排序后作为一条独立序列；
    太短的序列直接跳过。
    """
    ci = {c: i for i, c in enumerate(cols)}
    vid = arr[:, ci["vid"]].astype(np.int64)
    t = arr[:, ci["t"]]
    order = np.lexsort((t, vid))
    arr = arr[order]
    vid = vid[order]

    feats = _feature_matrix(arr, cols)
    risk = feats[:, FEATURES.index("risk")]

    cuts = np.flatnonzero(np.diff(vid) != 0) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(vid)]))

    Xs: List[np.ndarray] = []
    ys: List[float] = []
    for s, e in zip(starts, ends):
        n = int(e - s)
        if n < window + horizon:
            continue
        last = n - window - horizon
        for i in range(0, last + 1, stride):
            Xs.append(feats[s + i: s + i + window])
            fut = risk[s + i + window: s + i + window + horizon]
            ys.append(1.0 if float(fut.max()) > risk_threshold else 0.0)

    if not Xs:
        X = np.zeros((0, window, len(FEATURES)), dtype=np.float32)
        y = np.zeros((0,), dtype=np.float32)
    else:
        X = np.stack(Xs).astype(np.float32)
        y = np.asarray(ys, dtype=np.float32)
    return Dataset(X=X, y=y, window=window, feature_names=FEATURES)
