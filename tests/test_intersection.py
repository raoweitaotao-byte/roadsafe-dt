import math

import pytest

from roadsafe.intersection import (
    FLOW_EW_LEFT,
    FLOW_EW_THROUGH,
    FLOW_NS,
    PHASE_EW_LEFT_GREEN,
    PHASE_EW_THROUGH_GREEN,
    PHASE_NS_THROUGH_GREEN,
    PHASE_PED_WALK,
    ConflictZonePET,
    Crosswalk,
    Pedestrian,
    PedestrianManager,
    PETMonitor,
    SignalController,
)
from roadsafe.network import build_corridor, build_intersection_paths


def test_signal_cycle_states():
    sig = SignalController(green=10, yellow=2, all_red=1, walk=6, flash=3)
    assert sig.cycle == 52
    assert sig.vehicle_state(0.0) == "green"
    assert sig.ew_through_state(0.0) == "green"
    assert sig.ew_through_state(10.5) == "yellow"
    assert sig.ew_through_state(12.5) == "red"
    # 13~21 s 受保护左转，东西直行为红
    assert sig.ew_left_state(13.5) == "green"
    assert sig.ew_through_state(13.5) == "red"
    # 25~39 s 南北直行
    assert sig.ns_state(25.5) == "green"
    # 43~49 s 行人相位
    assert sig.pedestrian_state(43.5) == "walk"
    assert sig.pedestrian_state(49.5) == "flash"
    phase, _ = sig.phase_at(0.0)
    assert phase == PHASE_EW_THROUGH_GREEN
    assert sig.phase_at(13.5)[0] == PHASE_EW_LEFT_GREEN
    assert sig.phase_at(25.5)[0] == PHASE_NS_THROUGH_GREEN
    assert sig.phase_at(43.5)[0] == PHASE_PED_WALK


def test_crosswalk_contains():
    cw = Crosswalk(x=300.0, width=6.0)
    assert cw.contains_x(297.0)
    assert cw.contains_x(303.0)
    assert not cw.contains_x(296.9)
    assert not cw.contains_x(303.1)


def test_pedestrian_moves_and_deactivates():
    p = Pedestrian(pid=1, x=300.0, y=7.5, y_target=-7.5, v=10.0)
    p.update(0.5)
    assert p.y == 2.5
    p.update(2.0)
    assert p.y == -7.5
    assert not p.active


def test_pedestrian_manager_spawns_in_walk_window():
    cw = Crosswalk(x=100.0, width=6.0)
    mgr = PedestrianManager(cw, speed=1.25, flow=50.0, road_half_width=7.0, seed=1)
    sig = SignalController(green=10, yellow=2, all_red=1, walk=12, flash=5)
    t = 0.0
    while t < 60.0:
        mgr.step(t, 0.1, sig)
        t += 0.1
    assert mgr.total > 0


def test_pet_lane_aware():
    pet = PETMonitor(threshold=3.0)
    # 同一车道：车辆与行人占用同时发生 -> PET=0，计为冲突
    pet.update(0.0, {0: {1}}, {0: {9}})
    pet.update(1.0, {0: {1}}, {0: {9}})
    pet.update(2.0, {0: set()}, {0: set()})
    pet.finalize(2.0)
    min_pet, conflicts = pet.compute()
    assert min_pet == 0.0
    assert conflicts >= 1


def test_pet_different_lanes_no_conflict():
    pet = PETMonitor(threshold=3.0)
    pet.update(0.0, {0: {1}}, {1: {9}})
    pet.update(1.0, {0: set()}, {1: set()})
    pet.finalize(1.0)
    min_pet, conflicts = pet.compute()
    assert min_pet is None
    assert conflicts == 0


def test_intersection_turn_geometry_continuous():
    road = build_corridor(length=600.0, lanes_per_direction=2, lane_width=3.5)
    paths = build_intersection_paths(
        road, x=300.0, crosswalk_width=6.0, radius=7.0,
        cross_length=200.0, speed_limit=16.7, first_index=road.num_lanes,
    )
    turn = paths.east_left
    assert turn.length == pytest.approx(7.0 * math.pi / 2.0)
    start = turn.point(0.0, 0.0)
    end = turn.point(turn.length, 0.0)
    assert start.x == pytest.approx(295.0)
    assert start.y == pytest.approx(1.75)
    assert end.x == pytest.approx(paths.north.x)
    assert end.y == pytest.approx(8.75)
    # 起终点航向与进出车道一致
    h0 = turn.heading_at(0.0)
    h1 = turn.heading_at(turn.length)
    assert h0.x == pytest.approx(1.0) and h0.y == pytest.approx(0.0)
    assert h1.x == pytest.approx(0.0) and h1.y == pytest.approx(1.0)
    assert turn.curvature(0.0) == pytest.approx(1.0 / 7.0)
    # 南北引道与左转终点对齐
    assert paths.north.x == pytest.approx(end.x)
    assert paths.south.x == pytest.approx(paths.west_left.point(paths.west_left.length).x)


def test_conflict_zone_pet_detects_simultaneous_occupancy():
    pet = ConflictZonePET(threshold=3.0)
    pet.update(0.0, {FLOW_EW_THROUGH: {1}, FLOW_NS: set(), FLOW_EW_LEFT: set()})
    pet.update(1.0, {FLOW_EW_THROUGH: {1}, FLOW_NS: {2}, FLOW_EW_LEFT: set()})
    pet.update(2.0, {FLOW_EW_THROUGH: set(), FLOW_NS: {2}, FLOW_EW_LEFT: set()})
    pet.finalize(2.0)
    min_pet, conflicts = pet.compute()
    assert min_pet == 0.0
    assert conflicts >= 1


def test_conflict_zone_pet_clearance_ok():
    pet = ConflictZonePET(threshold=3.0)
    pet.update(0.0, {FLOW_EW_THROUGH: {1}, FLOW_NS: set(), FLOW_EW_LEFT: set()})
    pet.update(1.0, {FLOW_EW_THROUGH: set(), FLOW_NS: set(), FLOW_EW_LEFT: set()})
    pet.update(5.0, {FLOW_EW_THROUGH: set(), FLOW_NS: {2}, FLOW_EW_LEFT: set()})
    pet.update(6.0, {FLOW_EW_THROUGH: set(), FLOW_NS: set(), FLOW_EW_LEFT: set()})
    pet.finalize(6.0)
    min_pet, conflicts = pet.compute()
    assert min_pet == pytest.approx(4.0)
    assert conflicts == 0
