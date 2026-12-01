import numpy as np

from roadsafe.config import SimConfig
from roadsafe.dataset import FEATURES, build_dataset
from roadsafe.engine import COLUMNS, Simulation


def _run(**kw):
    cfg = SimConfig(duration=kw.pop("duration", 6.0), dt=kw.pop("dt", 0.02), **kw)
    return Simulation(cfg).run()


def test_clock_and_shapes():
    res = _run()
    m = res["metrics"]
    assert m["steps"] == 300
    assert res["trajectory"].shape[1] == len(COLUMNS)
    assert m["vehicles_spawned"] > 0


def test_deterministic_with_same_seed():
    a = _run(seed=11)["metrics"]
    b = _run(seed=11)["metrics"]
    assert a == b


def test_different_seed_changes_traffic():
    a = _run(seed=1)["metrics"]
    b = _run(seed=2)["metrics"]
    assert a["avg_speed_mps"] != b["avg_speed_mps"]


def test_speeds_non_negative_and_finite():
    arr = _run()["trajectory"]
    i_v = COLUMNS.index("v")
    assert np.all(arr[:, i_v] >= 0.0)
    assert np.all(np.isfinite(arr[:, i_v]))


def test_geometry_clearance_recorded():
    m = _run(dt=0.01)["metrics"]
    assert m["min_clearance_m"] is not None
    assert m["collision_tol_m"] == 0.001


def test_dataset_windows():
    res = _run(duration=8.0, dt=0.01)
    ds = build_dataset(
        res["trajectory"], COLUMNS, window=16, horizon=50, stride=10, label_ttc=1.5
    )
    if len(ds):
        assert ds.X.shape[1] == 16
        assert ds.X.shape[2] == len(FEATURES)
        assert np.all(np.isfinite(ds.X))
        assert set(np.unique(ds.y)).issubset({0.0, 1.0})


def test_v03_metrics_present():
    m = _run(duration=10.0)["metrics"]
    for key in (
        "lane_changes", "driver_impaired_ratio", "intersection",
        "pedestrians_crossed", "min_pet_s", "pet_conflicts",
        "cross_pet_s", "cross_pet_conflicts", "left_turns", "ns_through_exits",
    ):
        assert key in m
    assert m["intersection"] is True
    assert 0.0 <= m["driver_impaired_ratio"] <= 1.0


def test_no_geometric_penetration():
    m = _run(duration=20.0, dt=0.01)["metrics"]
    assert m["collisions"] == 0
    assert m["min_clearance_m"] is not None
    assert m["min_clearance_m"] >= 0.0

