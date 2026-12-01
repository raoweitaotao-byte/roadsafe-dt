import numpy as np

from roadsafe.dataset import build_dataset
from roadsafe.fetch_real_data import fetch
from roadsafe.io_ngsim import UNIFIED_COLUMNS, to_trajectory, validate
from roadsafe.reference_data import generate_reference_observations


def test_reference_observations_schema():
    obs = generate_reference_observations(seed=1, duration=8.0, fps=10.0)
    stats = validate(obs)
    assert stats["rows"] > 0
    assert stats["vehicles"] > 0
    assert stats["finite_ratio"] == 1.0
    arr, cols = to_trajectory(obs)
    assert cols == UNIFIED_COLUMNS
    assert arr.shape[1] == len(UNIFIED_COLUMNS)
    assert np.all(np.isfinite(arr))


def test_fetch_falls_back_offline(tmp_path):
    out = tmp_path / "reference.npz"
    # 不提供 URL，模拟离线：必须回退到合成参考数据
    res = fetch(out, url=None)
    assert res["source"] == "synthetic-reference"
    assert out.exists()

    z = np.load(out)
    arr, cols = z["data"], [str(c) for c in z["columns"]]
    assert cols == UNIFIED_COLUMNS
    assert str(z["source"]) == "synthetic-reference"
    ds = build_dataset(arr, cols, window=8, horizon=20, stride=10, label_ttc=1.5)
    assert ds.X.shape[1] == 8
    assert len(ds) > 0
