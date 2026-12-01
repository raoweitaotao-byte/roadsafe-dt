import math

import pytest

from roadsafe.lane_change import curvature, plan_lane_change, quintic


def test_quintic_boundary_conditions():
    d, T = -3.5, 2.0
    y0, v0, a0 = quintic(d, T, 0.0)
    y1, v1, a1 = quintic(d, T, T)
    assert y0 == pytest.approx(d, abs=1e-9)
    assert v0 == pytest.approx(0.0, abs=1e-9)
    assert a0 == pytest.approx(0.0, abs=1e-9)
    assert y1 == pytest.approx(0.0, abs=1e-6)
    assert v1 == pytest.approx(0.0, abs=1e-6)
    assert a1 == pytest.approx(0.0, abs=1e-6)


def test_quintic_monotonic_lateral_displacement():
    d = 3.5
    prev = d
    for k in range(1, 101):
        y, _, _ = quintic(d, 2.0, 2.0 * k / 100)
        assert y <= prev + 1e-9
        prev = y


def test_plan_respects_lateral_accel_and_jerk():
    plan = plan_lane_change(3.5, speed=16.7, a_lat_max=1.5, jerk_max=1.5)
    assert plan.a_lat_peak <= 1.5 + 1e-6
    assert plan.jerk_peak <= 1.5 + 1e-6


def test_plan_duration_shorter_at_high_speed():
    slow = plan_lane_change(3.5, speed=4.0, heading_max=math.radians(12.0))
    fast = plan_lane_change(3.5, speed=16.7, heading_max=math.radians(12.0))
    # 低速时航向角约束更强，需要更长换道时间
    assert slow.duration > fast.duration


def test_curvature_and_centripetal_accel_bound():
    d, v = 3.5, 16.7
    plan = plan_lane_change(d, speed=v, a_lat_max=1.5, jerk_max=1.5)
    T = plan.duration
    peak = 0.0
    for k in range(0, 201):
        _, ydot, yddot = quintic(d, T, T * k / 200)
        kap = curvature(ydot, yddot, v)
        peak = max(peak, v * v * kap)
    # 规划器选出的时长应使向心加速度不超过 a_lat_max
    assert peak <= 1.5 + 0.05
    assert plan.a_lat_peak <= 1.5 + 1e-9


def test_zero_offset_plan_is_noop():
    plan = plan_lane_change(0.0, speed=10.0)
    assert plan.duration == 0.0
