import numpy as np

from roadsafe.config import SimConfig
from roadsafe.engine import COLUMNS, Simulation
from roadsafe.store import DatasetStore, build_dataset_from_store


def _fake_run(seed=0):
    cfg = SimConfig(duration=5.0, dt=0.02, seed=seed)
    return Simulation(cfg).run()


def test_store_persists_and_reloads(tmp_path):
    res = _fake_run()
    store = DatasetStore(tmp_path / "store")
    rec = store.add_run(
        res["trajectory"], COLUMNS, seed=0, duration=5.0, dt=0.02, metrics=res["metrics"]
    )
    assert rec.name == "run_0001"
    assert (tmp_path / "store" / "manifest.json").exists()

    store2 = DatasetStore(tmp_path / "store")
    assert len(store2) == 1
    arr, cols = store2.load(store2.records[0])
    assert arr.shape[1] == len(cols) == len(COLUMNS)
    assert np.allclose(arr[:, 0].min(), res["trajectory"][:, 0].min())


def test_build_dataset_from_multiple_runs(tmp_path):
    store = DatasetStore(tmp_path / "store")
    for seed in (1, 2):
        res = _fake_run(seed)
        store.add_run(res["trajectory"], COLUMNS, seed, 5.0, 0.02, res["metrics"])

    ds = build_dataset_from_store(store, store.records, window=8, horizon=20, stride=5)
    if len(ds):
        assert ds.X.shape[1] == 8
        assert np.all(np.isfinite(ds.X))
        assert set(np.unique(ds.y)).issubset({0.0, 1.0})
