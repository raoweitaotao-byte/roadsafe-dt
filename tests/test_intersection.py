import math

from roadsafe.intersection import (
    PHASE_FLASH,
    PHASE_GREEN,
    PHASE_WALK,
    Crosswalk,
    Pedestrian,
    PedestrianManager,
    PETMonitor,
    SignalController,
)


def test_signal_cycle_states():
    sig = SignalController(green=10, yellow=2, all_red=1, walk=6, flash=3)
    assert sig.cycle == 22
    assert sig.vehicle_state(0.0) == "green"
    assert sig.vehicle_state(11.0) == "yellow"
    assert sig.vehicle_state(12.5) == "red"      # all_red
    assert sig.pedestrian_state(13.0) == "walk"
    assert sig.pedestrian_state(20.0) == "flash"
    phase, _ = sig.phase_at(0.0)
    assert phase == PHASE_GREEN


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
    while t < 14.0:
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
