import math

from roadsafe.car_following import idm_accel
from roadsafe.safety import drac, risk_score, thw, ttc


def test_idm_free_flow_accelerates():
    a = idm_accel(v=5.0, v0=16.0, gap=math.inf, dv=0.0,
                  a_max=2.6, b_comf=2.2, s0=1.8, headway=1.1)
    assert a > 0


def test_idm_approaching_leader_brakes():
    near = idm_accel(v=16.0, v0=16.0, gap=8.0, dv=6.0,
                     a_max=2.6, b_comf=2.2, s0=1.8, headway=1.1)
    far = idm_accel(v=16.0, v0=16.0, gap=80.0, dv=6.0,
                    a_max=2.6, b_comf=2.2, s0=1.8, headway=1.1)
    assert near < far
    assert near < 0


def test_idm_monotonic_in_gap():
    vals = [
        idm_accel(12.0, 16.0, g, 2.0, 2.6, 2.2, 1.8, 1.1)
        for g in (5, 10, 20, 40, 80)
    ]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


def test_ttc_and_drac():
    assert math.isinf(ttc(20.0, 10.0, 10.0))
    assert abs(ttc(20.0, 15.0, 10.0) - 4.0) < 1e-9
    assert ttc(0.0, 15.0, 10.0) == 0.0
    assert abs(drac(10.0, 15.0, 10.0) - 25.0 / 20.0) < 1e-9
    assert drac(10.0, 10.0, 15.0) == 0.0


def test_thw():
    assert abs(thw(20.0, 10.0) - 2.0) < 1e-9
    assert math.isinf(thw(20.0, 0.0))


def test_risk_score_range_and_monotonicity():
    low = risk_score(10.0, 0.0, 80.0)
    high = risk_score(0.4, 6.0, 2.0)
    assert 0.0 <= low <= 1.0
    assert 0.0 <= high <= 1.0
    assert high > low
