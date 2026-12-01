"""IDM 参数标定（v0.2）。

v0.1 的 IDM 参数直接取自 Treiber & Kesting 的经典值，没有用真实轨迹标定。
本模块提供一条**可复现的标定流程**：

    观测数据 (v, gap, Δv, a)
        -> 定义目标函数  RMSE(a_pred(params), a_obs)
        -> 坐标下降（逐参数网格搜索，步长逐轮收缩）
        -> 输出标定后的 (v0, T, a_max, b_comf, s0) 与拟合优度

由于仓库不随附 HighD / NGSIM 数据（许可原因），这里提供：
    1. `synthetic_self_test()`：用已知参数生成带噪数据，验证能标定回来；
    2. 读取 `roadsafe` 自身轨迹（v/gap/rel_v/a）做标定；
    3. 配合 `io_ngsim.py` 读取真实轨迹后标定。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# 待标定参数的默认值与搜索下界/上界
DEFAULT_PARAMS = {
    "v0": 16.7,      # 期望速度 m/s
    "T": 1.1,        # 期望车头时距 s
    "a": 2.6,        # 最大加速度 m/s^2
    "b": 2.2,        # 舒适减速度 m/s^2
    "s0": 1.5,       # 静止最小间距 m
}
BOUNDS = {
    "v0": (8.0, 30.0),
    "T": (0.3, 2.5),
    "a": (0.8, 5.0),
    "b": (0.8, 5.0),
    "s0": (0.5, 4.0),
}


def idm_accel_vec(
    v: np.ndarray,
    gap: np.ndarray,
    dv: np.ndarray,
    v0: float,
    T: float,
    a: float,
    b: float,
    s0: float,
) -> np.ndarray:
    """向量化 IDM 加速度，便于批量标定。"""
    v = np.asarray(v, dtype=np.float64)
    gap = np.maximum(np.asarray(gap, dtype=np.float64), 0.05)
    dv = np.asarray(dv, dtype=np.float64)
    free = 1.0 - np.power(np.maximum(v, 0.0) / max(v0, 1e-6), 4)
    s_star = s0 + np.maximum(0.0, v * T + v * dv / (2.0 * math.sqrt(max(a, 1e-6) * max(b, 1e-6))))
    interact = np.square(s_star / gap)
    return a * (free - interact)


def rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(pred - obs))))


def _objective(params: Dict[str, float], data: Dict[str, np.ndarray]) -> float:
    pred = idm_accel_vec(
        data["v"], data["gap"], data["dv"],
        params["v0"], params["T"], params["a"], params["b"], params["s0"],
    )
    return rmse(pred, data["a"])


def _nelder_mead(
    func,
    x0: np.ndarray,
    max_iter: int = 600,
    tol: float = 1e-8,
) -> np.ndarray:
    """无导数 Nelder–Mead 单纯形法（不依赖 scipy）。"""
    n = len(x0)
    simplex = [x0.astype(np.float64).copy()]
    for i in range(n):
        p = x0.astype(np.float64).copy()
        p[i] += 0.15 if p[i] == 0 else 0.15 * abs(p[i])
        simplex.append(p)
    vals = [func(p) for p in simplex]
    for _ in range(max_iter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + tol):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + 1.0 * (centroid - simplex[-1])
        fr = func(xr)
        if fr < vals[0]:
            xe = centroid + 2.0 * (centroid - simplex[-1])
            fe = func(xe)
            if fe < fr:
                simplex[-1], vals[-1] = xe, fe
            else:
                simplex[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = func(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = func(simplex[i])
    best = int(np.argmin(vals))
    return simplex[best]


def calibrate_idm(
    data: Dict[str, np.ndarray],
    initial: Optional[Dict[str, float]] = None,
    iterations: int = 8,
    shrink: float = 0.6,
) -> Dict[str, object]:
    """Nelder–Mead + 坐标精细搜索标定 IDM。

    data 需包含等长一维数组：v, gap, dv, a。
    返回 {"params":..., "rmse":..., "initial_rmse":..., "n":...}。
    """
    v = np.asarray(data["v"], dtype=np.float64).ravel()
    gap = np.asarray(data["gap"], dtype=np.float64).ravel()
    dv = np.asarray(data["dv"], dtype=np.float64).ravel()
    a = np.asarray(data["a"], dtype=np.float64).ravel()
    keep = (
        np.isfinite(v) & np.isfinite(gap) & np.isfinite(dv) & np.isfinite(a)
        & (gap > 0.05) & (gap < 300.0) & (v >= 0.0)
    )
    clean = {"v": v[keep], "gap": gap[keep], "dv": dv[keep], "a": a[keep]}
    if len(clean["v"]) < 20:
        raise ValueError("有效标定样本不足（需要至少 20 条）")

    keys = list(DEFAULT_PARAMS)
    init = dict(initial or DEFAULT_PARAMS)
    for key, (lo, hi) in BOUNDS.items():
        init[key] = float(min(max(init[key], lo), hi))
    initial_rmse = _objective(init, clean)

    def unpack(theta: np.ndarray) -> Dict[str, float]:
        out = {}
        for k, val in zip(keys, np.exp(theta)):
            lo, hi = BOUNDS[k]
            out[k] = float(min(max(val, lo), hi))
        return out

    def objective_theta(theta: np.ndarray) -> float:
        return _objective(unpack(theta), clean)

    theta0 = np.log(np.array([init[k] for k in keys]))
    theta_best = _nelder_mead(objective_theta, theta0)
    params = unpack(theta_best)
    best = _objective(params, clean)

    # 坐标精细搜索做最后抛光
    span = 0.15
    for _ in range(max(iterations // 2, 2)):
        factors = np.linspace(1.0 - span, 1.0 + span, 13)
        for key in keys:
            lo, hi = BOUNDS[key]
            base = params[key]
            local_best, local_val = base, best
            for factor in factors:
                cand = float(min(max(base * factor, lo), hi))
                if cand == base:
                    continue
                params[key] = cand
                val = _objective(params, clean)
                if val < local_val - 1e-12:
                    local_best, local_val = cand, val
            params[key] = local_best
            best = min(best, local_val)
        span *= shrink
    return {
        "params": {k: round(float(val), 4) for k, val in params.items()},
        "rmse": round(best, 4),
        "initial_rmse": round(initial_rmse, 4),
        "n": int(len(clean["v"])),
    }


def observations_from_trajectory(
    arr: np.ndarray, cols: Sequence[str]
) -> Dict[str, np.ndarray]:
    """从仿真/真实轨迹数组中提取 (v, gap, dv, a)。"""
    ci = {c: i for i, c in enumerate(cols)}
    v = arr[:, ci["v"]]
    gap = arr[:, ci["gap"]]
    dv = arr[:, ci["rel_v"]] if "rel_v" in ci else np.zeros_like(v)
    a = arr[:, ci["a"]]
    return {"v": v, "gap": gap, "dv": dv, "a": a}


def synthetic_self_test(seed: int = 0, n: int = 4000) -> Dict[str, object]:
    """用已知参数生成带噪观测，检验标定能否复原参数。"""
    rng = np.random.default_rng(seed)
    truth = {"v0": 18.0, "T": 1.2, "a": 2.4, "b": 2.0, "s0": 1.8}
    v = rng.uniform(2.0, 20.0, n)
    # 对数均匀采样间距，让跟驰（小间距）样本更充分，参数更可辨识
    gap = np.exp(rng.uniform(np.log(2.5), np.log(100.0), n))
    dv = rng.uniform(-6.0, 8.0, n)
    acc = idm_accel_vec(
        v, gap, dv, truth["v0"], truth["T"], truth["a"], truth["b"], truth["s0"]
    )
    acc = acc + rng.normal(0.0, 0.05, n)
    result = calibrate_idm({"v": v, "gap": gap, "dv": dv, "a": acc})
    recovered = result["params"]
    rel_err = {
        k: round(abs(recovered[k] - truth[k]) / truth[k], 4) for k in truth
    }
    return {
        "truth": truth,
        "recovered": recovered,
        "relative_error": rel_err,
        "rmse": result["rmse"],
        "max_relative_error": max(rel_err.values()),
    }
