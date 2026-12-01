import numpy as np
import torch

from roadsafe.config import SimConfig
from roadsafe.dataset import NEIGHBOR_FEATURES, build_dataset
from roadsafe.engine import COLUMNS, Simulation
from roadsafe.transformer import RiskTransformer


def test_neighbor_features_shape_and_mask():
    cfg = SimConfig(duration=12.0, dt=0.02)
    res = Simulation(cfg).run()
    ds = build_dataset(
        res["trajectory"], COLUMNS, window=8, horizon=20, stride=10,
        label_ttc=1.5, neighbor_k=3,
    )
    if len(ds) == 0:
        return
    assert ds.Xn is not None and ds.Xn_mask is not None
    assert ds.Xn.shape == (len(ds), 3, len(NEIGHBOR_FEATURES))
    assert ds.Xn_mask.shape == (len(ds), 3)
    assert set(np.unique(ds.Xn_mask)).issubset({0.0, 1.0})
    assert np.all(np.isfinite(ds.Xn))


def test_transformer_uses_interaction_and_handles_full_mask():
    torch.manual_seed(0)
    model = RiskTransformer(
        in_dim=8, d_model=16, nhead=2, num_layers=1,
        dim_feedforward=32, nbr_dim=4, use_interaction=True,
    )
    x = torch.randn(5, 10, 8)
    xn = torch.randn(5, 3, 4)
    mask = torch.ones(5, 3)
    mask[0] = 0.0  # 第一条样本没有任何邻居
    logits = model(x, xn, mask)
    assert logits.shape == (5,)
    assert torch.all(torch.isfinite(logits))


def test_transformer_without_interaction():
    model = RiskTransformer(in_dim=8, d_model=16, nhead=2, num_layers=1,
                            dim_feedforward=32, use_interaction=False)
    logits = model(torch.randn(4, 10, 8))
    assert logits.shape == (4,)
