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
    label_ttc: float = 3.0,
    risk_threshold: float = 0.99,
) -> Dataset:
    """把逐帧轨迹切成滑动窗口样本。

    标签定义（二者取"或"，均可配置）：
        - 未来 horizon 步内出现 **TTC < label_ttc** 的冲突（默认 3.0 s）；
        - 未来 horizon 步内风险值超过 risk_threshold（默认 0.99，即基本关闭）。

    用 TTC 而非风险值做主标签，是因为 TTC 是交通工程界公认、可直接对标的
    冲突指标；风险值只作为可视化的合成分，不参与监督信号。
    """
    ci = {c: i for i, c in enumerate(cols)}
    vid = arr[:, ci["vid"]].astype(np.int64)
    t = arr[:, ci["t"]]
    order = np.lexsort((t, vid))
    arr = arr[order]
    vid = vid[order]

    feats = _feature_matrix(arr, cols)
    risk = feats[:, FEATURES.index("risk")]
    ttc = feats[:, FEATURES.index("ttc")] * 20.0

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
            lo = s + i + window
            hi = lo + horizon
            hit = float(ttc[lo:hi].min()) < label_ttc or float(risk[lo:hi].max()) > risk_threshold
            ys.append(1.0 if hit else 0.0)

    if not Xs:
        X = np.zeros((0, window, len(FEATURES)), dtype=np.float32)
        y = np.zeros((0,), dtype=np.float32)
    else:
        X = np.stack(Xs).astype(np.float32)
        y = np.asarray(ys, dtype=np.float32)
    return Dataset(X=X, y=y, window=window, feature_names=FEATURES)
