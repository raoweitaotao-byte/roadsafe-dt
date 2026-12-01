import math

from roadsafe.core import OBB, SimClock, Vec2, obb_min_gap, obb_overlap, point_segment_distance


def test_vec_ops():
    a, b = Vec2(3, 4), Vec2(1, 2)
    assert a.norm == 5
    assert (a + b).as_tuple() == (4, 6)
    assert (a - b).as_tuple() == (2, 2)
    assert a.dot(b) == 11
    assert a.cross(b) == 2
    assert abs(a.unit().norm - 1.0) < 1e-12


def test_clock_has_no_drift():
    """微秒整数时钟：1000 秒 1 ms 步长，累计误差必须严格为 0。"""
    clock = SimClock(0.001)
    for _ in range(1_000_000):
        clock.tick()
    assert clock.t == 1000.0
    assert clock.t_us == 1_000_000_000
    assert clock.steps == 1_000_000


def test_obb_overlap_same_center():
    a = OBB(Vec2(0, 0), Vec2(1, 0), 2.3, 0.9)
    b = OBB(Vec2(0, 0), Vec2(1, 0), 2.3, 0.9)
    assert obb_overlap(a, b)
    assert obb_min_gap(a, b) < 0


def test_obb_overlap_detects_millimetre_gap():
    """间距 10 mm 时不应重叠；扩 5 mm 容差后应判定接触。"""
    a = OBB(Vec2(0, 0), Vec2(1, 0), 2.0, 1.0)     # 占 x ∈ [-2, 2]
    b = OBB(Vec2(4.01, 0), Vec2(1, 0), 2.0, 1.0)  # 占 x ∈ [2.01, 6.01]
    assert not obb_overlap(a, b, tol=0.0)
    assert obb_overlap(a, b, tol=0.006)
    assert abs(obb_min_gap(a, b) - 0.01) < 1e-9


def test_obb_rotated_separation():
    """旋转 90 度的细长车体不应误判为重叠。"""
    a = OBB(Vec2(0, 0), Vec2(1, 0), 2.3, 0.9)
    b = OBB(Vec2(0, 4.0), Vec2(0, 1), 2.3, 0.9)
    assert not obb_overlap(a, b)


def test_point_segment_distance():
    assert point_segment_distance(Vec2(0, 3), Vec2(-2, 0), Vec2(2, 0)) == 3.0
    assert point_segment_distance(Vec2(5, 0), Vec2(-2, 0), Vec2(2, 0)) == 3.0
    assert math.isclose(point_segment_distance(Vec2(1, 0), Vec2(0, 0), Vec2(0, 0)), 1.0)
