"""模型评估：与规则基线对比。

基线（Rule-based）直接使用"当前时刻的 TTC 越低越危险"这一交通工程常识，
它不需要训练、可解释性强，是检验 Transformer 是否真正学到东西的合理参照。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .dataset import Dataset, FEATURES
from .train import roc_auc
from .transformer import RiskTransformer


def predict(
    model: RiskTransformer,
    X: np.ndarray,
    Xn: np.ndarray | None = None,
    Xn_mask: np.ndarray | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i: i + batch_size])
            nb = torch.from_numpy(Xn[i: i + batch_size]) if Xn is not None else None
            mb = (
                torch.from_numpy(Xn_mask[i: i + batch_size])
                if Xn_mask is not None else None
            )
            out.append(torch.sigmoid(model(xb, nb, mb)).numpy())
    return np.concatenate(out) if out else np.zeros((0,), dtype=np.float32)


def binary_metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y).ravel()
    pred = (np.asarray(prob).ravel() >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y > 0.5)).sum())
    fp = int(((pred == 1) & (y <= 0.5)).sum())
    fn = int(((pred == 0) & (y > 0.5)).sum())
    tn = int(((pred == 0) & (y <= 0.5)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (tp + tn) / max(len(y), 1)
    return {
        "threshold": threshold,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": int(len(y)),
        "positive_rate": round(float(y.mean()) if len(y) else 0.0, 4),
    }


def baseline_scores(ds: Dataset) -> np.ndarray:
    """规则基线：用窗口最后一帧的 TTC 反序作为风险分数。"""
    i_ttc = FEATURES.index("ttc")
    ttc_last = ds.X[:, -1, i_ttc] * 20.0
    return -ttc_last  # TTC 越小，分数越高


def evaluate_all(
    model: RiskTransformer,
    ds: Dataset,
    threshold: float = 0.5,
) -> Dict[str, Dict]:
    prob = predict(model, ds.X, ds.Xn, ds.Xn_mask)
    model_metrics = binary_metrics(ds.y, prob, threshold)
    base = baseline_scores(ds)
    base_metrics = binary_metrics(ds.y, _minmax(base), threshold)

    return {
        "model": {
            **model_metrics,
            "auc": round(roc_auc(ds.y, prob), 4),
        },
        "baseline_ttc": {
            **{k: v for k, v in base_metrics.items() if k != "threshold"},
            "auc": round(roc_auc(ds.y, base), 4),
        },
        "n_samples": int(len(ds.y)),
        "positive_rate": round(float(ds.y.mean()) if len(ds.y) else 0.0, 4),
        "prob": prob,
    }


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)
