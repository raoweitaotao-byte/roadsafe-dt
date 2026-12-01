"""Transformer 风险预测模型的训练入口。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import Dataset
from .transformer import RiskTransformer


def stratified_split(y: np.ndarray, test_ratio: float = 0.2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """按类别分层划分训练/验证集。"""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y > 0.5)
    neg = np.flatnonzero(y <= 0.5)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos_va = max(int(len(pos) * test_ratio), 1) if len(pos) > 1 else 0
    n_neg_va = max(int(len(neg) * test_ratio), 1) if len(neg) > 1 else 0
    va = np.concatenate([pos[:n_pos_va], neg[:n_neg_va]])
    tr = np.concatenate([pos[n_pos_va:], neg[n_neg_va:]])
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


def _loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    Xn: np.ndarray | None = None,
    Xn_mask: np.ndarray | None = None,
) -> DataLoader:
    if Xn is not None and Xn_mask is not None:
        ds = TensorDataset(
            torch.from_numpy(X), torch.from_numpy(Xn),
            torch.from_numpy(Xn_mask), torch.from_numpy(y),
        )
    else:
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def _split_batch(batch):
    if len(batch) == 4:
        xb, xnb, mb, yb = batch
        return xb, xnb, mb, yb
    xb, yb = batch
    return xb, None, None, yb


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """基于秩的 AUC 计算，避免额外依赖 sklearn。"""
    y = np.asarray(y).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # 处理并列分数：用平均秩
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0
            ranks[order[i: j + 1]] = avg
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def train_model(
    ds: Dataset,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    test_ratio: float = 0.2,
    seed: int = 0,
    d_model: int = 64,
    num_layers: int = 2,
    nhead: int = 4,
    dropout: float = 0.1,
    verbose: bool = True,
) -> Tuple[RiskTransformer, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_idx, va_idx = stratified_split(ds.y, test_ratio, seed)
    X_tr, y_tr = ds.X[tr_idx], ds.y[tr_idx]
    X_va, y_va = ds.X[va_idx], ds.y[va_idx]
    use_interaction = ds.Xn is not None and ds.Xn_mask is not None
    Xn_tr = ds.Xn[tr_idx] if use_interaction else None
    m_tr = ds.Xn_mask[tr_idx] if use_interaction else None
    Xn_va = ds.Xn[va_idx] if use_interaction else None
    m_va = ds.Xn_mask[va_idx] if use_interaction else None
    nbr_dim = int(ds.Xn.shape[-1]) if use_interaction else 6

    model = RiskTransformer(
        in_dim=ds.X.shape[-1],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=d_model * 2,
        dropout=dropout,
        max_len=max(ds.window + 8, 64),
        nbr_dim=nbr_dim,
        use_interaction=use_interaction,
    )

    n_pos = float(y_tr.sum())
    n_neg = float(len(y_tr) - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(epochs, 1))

    tr_loader = _loader(X_tr, y_tr, batch_size, True, seed, Xn_tr, m_tr)
    va_loader = _loader(X_va, y_va, batch_size, False, seed, Xn_va, m_va)
    Xn_va_t = torch.from_numpy(Xn_va) if use_interaction else None
    m_va_t = torch.from_numpy(m_va) if use_interaction else None

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_auc, best_state = -1.0, None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in tr_loader:
            xb, xnb, mb, yb = _split_batch(batch)
            optim.zero_grad()
            logits = model(xb, xnb, mb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(
                torch.from_numpy(X_va), Xn_va_t, m_va_t
            )
            val_loss = float(criterion(val_logits, torch.from_numpy(y_va)))
            val_prob = torch.sigmoid(val_logits).numpy()
        auc = roc_auc(y_va, val_prob)

        history["train_loss"].append(running / max(seen, 1))
        history["val_loss"].append(val_loss)
        history["val_auc"].append(auc)

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose:
            print(f"  epoch {epoch:02d}/{epochs}  "
                  f"loss={running / max(seen, 1):.4f}  val_loss={val_loss:.4f}  auc={auc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_val_auc"] = best_auc
    history["train_seconds"] = round(time.time() - t0, 2)
    history["n_train"] = int(len(y_tr))
    history["n_val"] = int(len(y_va))
    history["positive_rate"] = float(ds.y.mean())
    history["num_parameters"] = model.num_parameters
    return model, history


def save_model(model: RiskTransformer, history: Dict, path: str | Path, extra: Dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "history": history,
            "config": {
                "in_dim": model.input_proj.in_features,
                "d_model": model.input_proj.out_features,
                "nhead": getattr(model, "nhead", 4),
                "num_layers": getattr(model, "num_layers", 2),
                "nbr_dim": getattr(model, "nbr_dim", 4),
                "use_interaction": model.use_interaction,
            },
            "extra": extra or {},
        },
        p,
    )
    (p.with_suffix(".json")).write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_model(path: str | Path) -> Tuple[RiskTransformer, Dict]:
    blob = torch.load(Path(path), map_location="cpu")
    cfg = blob["config"]
    model = RiskTransformer(
        in_dim=cfg["in_dim"],
        d_model=cfg["d_model"],
        nhead=cfg.get("nhead", 4),
        num_layers=cfg.get("num_layers", 2),
        dim_feedforward=cfg["d_model"] * 2,
        nbr_dim=cfg.get("nbr_dim", 4),
        use_interaction=cfg.get("use_interaction", False),
    )
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob
