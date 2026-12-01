from types import SimpleNamespace

from roadsafe.driver import (
    DISTRACTED,
    FATIGUED,
    NORMAL,
    Driver,
    sample_reaction_time,
)


def _cfg(**kw):
    base = dict(
        driver_model=True,
        distracted_prob=0.0,
        fatigued_prob=0.0,
        distracted_duration=4.0,
        fatigued_duration=10.0,
        rt_median=1.1,
        rt_sigma=0.25,
        fatigue_factor=1.35,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_sample_reaction_time_range():
    import random

    rng = random.Random(0)
    vals = [sample_reaction_time(rng, 1.1, 0.3) for _ in range(500)]
    assert all(0.3 <= x <= 4.0 for x in vals)
    assert 0.8 < sum(vals) / len(vals) < 2.0


def test_driver_perceive_delay_returns_stale_gap():
    import random

    rng = random.Random(0)
    d = Driver()
    d.enter(DISTRACTED, rng, _cfg())
    d.delay = 1.0
    # 每隔 0.5 s 观测一次间距：20, 15, 10, 5
    gaps = [20.0, 15.0, 10.0, 5.0]
    t = 0.0
    out = []
    for g in gaps:
        out.append(d.perceive(t, g, 0.0)[0])
        t += 0.5
    # 延迟 1 s 后，输出应明显滞后于当前观测
    assert out[-1] != gaps[-1]
    assert out[-1] >= 10.0


def test_state_returns_to_normal():
    import random

    rng = random.Random(0)
    cfg = _cfg()
    d = Driver.make(rng, cfg)
    d.enter(DISTRACTED, rng, cfg)
    assert d.state == DISTRACTED
    d.state_timer = 1.0
    for _ in range(20):
        d.update(rng, 0.1, cfg)
    assert d.state == NORMAL
    assert d.delay == 0.0


def test_disabled_driver_model_never_transitions():
    import random

    rng = random.Random(0)
    cfg = _cfg(driver_model=False, distracted_prob=1.0)
    d = Driver()
    for _ in range(100):
        d.update(rng, 0.1, cfg)
    assert d.state == NORMAL
