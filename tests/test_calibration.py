import numpy as np

from roadsafe.calibration import (
    DEFAULT_PARAMS,
    calibrate_idm,
    idm_accel_vec,
    synthetic_self_test,
)


def test_synthetic_self_test_recovers_parameters():
    res = synthetic_self_test(seed=0, n=3000)
    assert res["rmse"] < 0.1
    assert res["max_relative_error"] < 0.05


def test_returns_initial_when_data_follows_default():
    rng = np.random.default_rng(3)
    n = 1500
    v = rng.uniform(2, 20, n)
    gap = rng.uniform(2, 100, n)
    dv = rng.uniform(-5, 8, n)
    a = idm_accel_vec(
        v, gap, dv,
        DEFAULT_PARAMS["v0"], DEFAULT_PARAMS["T"], DEFAULT_PARAMS["a"],
        DEFAULT_PARAMS["b"], DEFAULT_PARAMS["s0"],
    )
    res = calibrate_idm({"v": v, "gap": gap, "dv": dv, "a": a})
    assert res["rmse"] < 0.2
    for key, val in DEFAULT_PARAMS.items():
        assert abs(res["params"][key] - val) / val < 0.1


def test_too_few_samples_raises():
    import pytest

    with pytest.raises(ValueError):
        calibrate_idm(
            {"v": np.array([1.0, 2.0]), "gap": np.array([5.0, 6.0]),
             "dv": np.array([0.0, 0.0]), "a": np.array([0.0, 0.0])}
        )
