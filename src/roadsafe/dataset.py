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

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

FEATURES = ["speed", "gap", "rel_v", "ttc", "drac", "risk", "lat", "type"]
SCALE = np.array([20.0, 100.0, 10.0, 20.0, 6.0, 1.0, 3.5, 2.0], dtype=np.float32)

# 交互图邻居特征（v0.2）：相对纵向距离 / 横向距离 / 速度差 / 车型
NEIGHBOR_FEATURES = ["rel_long", "rel_lat", "rel_speed", "type"]
NBR_SCALE = np.array([50.0, 7.0, 10.0, 2.0], dtype=np.float32)


@dataclass
class Dataset:
    X: np.ndarray          # (N, T, F)
    y: np.ndarray          # (N,)
    window: int
    feature_names: List[str]
    Xn: Optional[np.ndarray] = None        # (N, K, Fn) 邻居特征
    Xn_mask: Optional[np.ndarray] = None   # (N, K) 1 表示有效邻居
    neighbor_k: int = 0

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


def _frame_index(frame_key: np.ndarray) -> Tuple[np.ndarray, dict]:
    """按整毫秒时间戳分组，返回排序索引与 {时间键: (起, 止)}。"""
    order_t = np.argsort(frame_key, kind="stable")
    sk = frame_key[order_t]
    uk, first, counts = np.unique(sk, return_index=True, return_counts=True)
    slices = {int(k): (int(f), int(f + c)) for k, f, c in zip(uk, first, counts)}
    return order_t, slices


def _neighbor_arrays(
    arr: np.ndarray,
    cols: List[str],
    focal_rows: List[int],
    k: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """为每个样本的**窗口末帧**构建最近 K 个同向邻居。

    交互图只在同一行驶方向内建立（对向车流通过 PET 指标单独评价），
    特征为：相对纵向距离、相对横向距离、速度差、邻居车型。
    不足 K 个时用 0 填充，mask 标记有效性。
    """
    if k <= 0 or not focal_rows:
        return None, None
    ci = {c: i for i, c in enumerate(cols)}
    S = arr[:, ci["s"]]
    Y = arr[:, ci["y"]]
    V = arr[:, ci["v"]]
    TY = arr[:, ci["type"]]
    VID = arr[:, ci["vid"]]
    frame_key = np.round(arr[:, ci["t"]] * 1000.0).astype(np.int64)
    order_t, slices = _frame_index(frame_key)

    n = len(focal_rows)
    Xn = np.zeros((n, k, len(NEIGHBOR_FEATURES)), dtype=np.float32)
    mask = np.zeros((n, k), dtype=np.float32)

    for si, fi in enumerate(focal_rows):
        key = int(frame_key[fi])
        lo, hi = slices[key]
        rows = order_t[lo:hi]
        if len(rows) <= 1:
            continue
        fs, fy, fv, fvid = S[fi], Y[fi], V[fi], VID[fi]
        d = 1.0 if fy >= 0 else -1.0
        oy = Y[rows]
        same = np.sign(oy) == np.sign(fy)
        valid = same & (VID[rows] != fvid)
        if not np.any(valid):
            continue
        rel_long = (S[rows] - fs) * d / NBR_SCALE[0]
        rel_lat = (oy - fy) / NBR_SCALE[1]
        rel_speed = (V[rows] - fv) / NBR_SCALE[2]
        rel_type = TY[rows] / NBR_SCALE[3]
        dist = np.abs(rel_long)
        dist = np.where(valid, dist, np.inf)
        m = 0
        for pos in np.argsort(dist):
            if not np.isfinite(dist[pos]):
                break
            Xn[si, m, 0] = rel_long[pos]
            Xn[si, m, 1] = rel_lat[pos]
            Xn[si, m, 2] = rel_speed[pos]
            Xn[si, m, 3] = rel_type[pos]
            mask[si, m] = 1.0
            m += 1
            if m >= k:
                break
    return Xn, mask


def build_dataset(
    arr: np.ndarray,
    cols: List[str],
    window: int = 32,
    horizon: int = 200,
    stride: int = 10,
    label_ttc: float = 3.0,
    risk_threshold: float = 0.99,
    neighbor_k: int = 4,
) -> Dataset:
    """把逐帧轨迹切成滑动窗口样本。

    标签定义（二者取"或"，均可配置）：
        - 未来 horizon 步内出现 **TTC < label_ttc** 的冲突（默认 3.0 s）；
        - 未来 horizon 步内风险值超过 risk_threshold（默认 0.99，即基本关闭）。

    用 TTC 而非风险值做主标签，是因为 TTC 是交通工程界公认、可直接对标的
    冲突指标；风险值只作为可视化的合成分，不参与监督信号。

    neighbor_k > 0 时，额外为每个样本提取窗口末帧的 K 个最近同向邻居，
    用于交互图注意力预测（v0.2）。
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
    focal_rows: List[int] = []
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
            focal_rows.append(s + i + window - 1)

    if not Xs:
        X = np.zeros((0, window, len(FEATURES)), dtype=np.float32)
        y = np.zeros((0,), dtype=np.float32)
        Xn = np.zeros((0, neighbor_k, len(NEIGHBOR_FEATURES)), dtype=np.float32)
        mask = np.zeros((0, neighbor_k), dtype=np.float32)
    else:
        X = np.stack(Xs).astype(np.float32)
        y = np.asarray(ys, dtype=np.float32)
        Xn, mask = _neighbor_arrays(arr, cols, focal_rows, neighbor_k)
    return Dataset(
        X=X, y=y, window=window, feature_names=FEATURES,
        Xn=Xn, Xn_mask=mask, neighbor_k=neighbor_k,
    )
