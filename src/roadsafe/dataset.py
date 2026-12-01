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

# 交互图邻居特征（v0.3）：在**焦点车航向坐标系**下描述任意道路使用者。
# 不再限定"同向邻居"，对向车、横向来车、行人都进入图。
NEIGHBOR_FEATURES = ["rel_x", "rel_y", "rel_vx", "rel_vy", "rel_dh", "kind"]
NBR_SCALE = np.array([50.0, 25.0, 10.0, 10.0, 3.0, 3.0], dtype=np.float32)
NBR_RADIUS = 60.0  # 交互半径（米）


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
    """为每个样本的**窗口末帧**构建半径内的全道路使用者交互图。

    与 v0.2 只取同向邻居不同，这里以焦点车航向为坐标轴，纳入
    周边任意方向的车辆与行人（kind=3），特征为：

        相对纵向位置、相对横向位置、相对纵向速度、相对横向速度、
        相对航向、使用者类型

    这样对向车流与交叉车流的交互也会进入预测模型，而不是只靠 PET 事后评价。
    不足 K 个时用 0 填充，mask 标记有效性。
    """
    if k <= 0 or not focal_rows:
        return None, None
    ci = {c: i for i, c in enumerate(cols)}
    X = arr[:, ci["x"]]
    Y = arr[:, ci["y"]]
    V = arr[:, ci["v"]]
    VID = arr[:, ci["vid"]]
    KIND = arr[:, ci["kind"]] if "kind" in ci else np.zeros(len(arr))
    if "heading" in ci:
        H = arr[:, ci["heading"]]
    else:
        H = np.where(Y >= 0.0, 0.0, np.pi)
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
        fvid = VID[fi]
        dx = X[rows] - X[fi]
        dy = Y[rows] - Y[fi]
        dist = np.hypot(dx, dy)
        valid = (VID[rows] != fvid) & (dist <= NBR_RADIUS)
        if not np.any(valid):
            continue

        h = float(H[fi])
        ch, sh = np.cos(h), np.sin(h)
        rel_x = (dx * ch + dy * sh) / NBR_SCALE[0]
        rel_y = (-dx * sh + dy * ch) / NBR_SCALE[1]
        vx = V[rows] * np.cos(H[rows])
        vy = V[rows] * np.sin(H[rows])
        v0 = float(V[fi])
        rel_vx = (vx - v0 * ch) / NBR_SCALE[2]
        rel_vy = (vy - v0 * sh) / NBR_SCALE[3]
        rel_dh = np.arctan2(np.sin(H[rows] - h), np.cos(H[rows] - h)) / NBR_SCALE[4]
        rel_kind = KIND[rows] / NBR_SCALE[5]

        dist = np.where(valid, dist, np.inf)
        m = 0
        for pos in np.argsort(dist):
            if not np.isfinite(dist[pos]):
                break
            Xn[si, m, 0] = rel_x[pos]
            Xn[si, m, 1] = rel_y[pos]
            Xn[si, m, 2] = rel_vx[pos]
            Xn[si, m, 3] = rel_vy[pos]
            Xn[si, m, 4] = rel_dh[pos]
            Xn[si, m, 5] = rel_kind[pos]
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

    neighbor_k > 0 时，额外为每个样本提取窗口末帧半径内的 K 个道路使用者
    （含对向车、交叉车与行人），用于交互图注意力预测（v0.3）。
    """
    ci = {c: i for i, c in enumerate(cols)}
    # 行人（kind=3）只作为交互邻居，不作为预测目标；
    # 但保留在 arr 中供邻居提取使用。
    kind = arr[:, ci["kind"]] if "kind" in ci else np.zeros(len(arr))
    veh_rows = np.flatnonzero(kind != 3.0)
    if len(veh_rows) == 0:
        X = np.zeros((0, window, len(FEATURES)), dtype=np.float32)
        return Dataset(
            X=X, y=np.zeros((0,), dtype=np.float32), window=window,
            feature_names=FEATURES,
            Xn=np.zeros((0, neighbor_k, len(NEIGHBOR_FEATURES)), dtype=np.float32),
            Xn_mask=np.zeros((0, neighbor_k), dtype=np.float32),
            neighbor_k=neighbor_k,
        )
    vid_all = arr[:, ci["vid"]].astype(np.int64)
    t_all = arr[:, ci["t"]]
    order = np.lexsort((t_all[veh_rows], vid_all[veh_rows]))
    veh_rows = veh_rows[order]
    vid = vid_all[veh_rows]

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
            rows = veh_rows[s + i: s + i + window]
            Xs.append(feats[rows])
            lo = s + i + window
            hi = lo + horizon
            lab_rows = veh_rows[lo:hi]
            hit = (
                float(ttc[lab_rows].min()) < label_ttc
                or float(risk[lab_rows].max()) > risk_threshold
            )
            ys.append(1.0 if hit else 0.0)
            focal_rows.append(int(veh_rows[s + i + window - 1]))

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
