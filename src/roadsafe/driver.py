"""驾驶员状态机与反应时间模型（v0.2）。

旧版（v0.1）用泊松触发的外生"分心急刹"制造冲突，缺少认知过程。
本模块把驾驶员建成一个三状态机：

    NORMAL --(λ_d)--> DISTRACTED --(持续时间)--> NORMAL
    NORMAL --(λ_f)--> FATIGUED   --(持续时间)--> NORMAL

状态转移用指数等待时间（每秒转移概率）。进入分心/疲劳时从**对数正态分布**
采样一次反应时间（交通心理学中常用的 RT 分布），在此后一段时间内，
车辆对外界（前车、信号灯、人行横道）的感知被延迟——这正是分心/疲劳
导致追尾与闯红灯的机理，而不是"凭空猛踩刹车"。

为避免影响正常状态下的跟驰稳定性：
    - NORMAL 状态感知延迟为 0（IDM 即时响应）；
    - DISTRACTED / FATIGUED 状态感知滞后 RT，且疲劳状态再乘以放大系数。
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple

NORMAL = 0
DISTRACTED = 1
FATIGUED = 2

STATE_NAMES = {NORMAL: "normal", DISTRACTED: "distracted", FATIGUED: "fatigued"}


def sample_reaction_time(rng: random.Random, median: float, sigma: float) -> float:
    """从对数正态分布采样反应时间（秒）。

    中位数为 `median`，对数标准差 `sigma`。结果裁剪到 [0.3, 4.0] 秒，
    避免极端样本破坏数值稳定性。
    """
    if median <= 0:
        return 0.0
    mu = math.log(median)
    rt = rng.lognormvariate(mu, max(sigma, 1e-6))
    return min(max(rt, 0.3), 4.0)


@dataclass
class Driver:
    """单个驾驶员的状态与感知缓存。

    感知缓存 `history` 保存最近若干步的 (t, gap, dv)，
    `perceive` 返回 `delay` 秒之前的观测，从而模拟认知/反应滞后。
    """

    state: int = NORMAL
    state_timer: float = 0.0
    delay: float = 0.0
    history: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=512)
    )

    # ---------------------------------------------------------- 构造
    @classmethod
    def make(cls, rng: random.Random, cfg) -> "Driver":
        d = cls()
        # 初始有少量驾驶员已处于分心/疲劳状态，更贴近真实车流
        r = rng.random()
        if r < cfg.distracted_prob:
            d.enter(DISTRACTED, rng, cfg)
        elif r < cfg.distracted_prob + cfg.fatigued_prob:
            d.enter(FATIGUED, rng, cfg)
        return d

    # ---------------------------------------------------------- 状态
    def enter(self, state: int, rng: random.Random, cfg) -> None:
        self.state = state
        if state == NORMAL:
            self.state_timer = 0.0
            self.delay = 0.0
            return
        if state == DISTRACTED:
            self.state_timer = max(
                rng.expovariate(1.0 / max(cfg.distracted_duration, 0.1)), 0.5
            )
            self.delay = min(
                sample_reaction_time(rng, cfg.rt_median, cfg.rt_sigma), 1.0
            )
        else:  # FATIGUED
            self.state_timer = max(
                rng.expovariate(1.0 / max(cfg.fatigued_duration, 0.1)), 1.0
            )
            rt = sample_reaction_time(rng, cfg.rt_median, cfg.rt_sigma)
            self.delay = min(rt * cfg.fatigue_factor, 1.4)

    def update(self, rng: random.Random, dt: float, cfg) -> None:
        """推进状态机一步。"""
        if not cfg.driver_model:
            return
        if self.state == NORMAL:
            if rng.random() < cfg.distracted_prob * dt:
                self.enter(DISTRACTED, rng, cfg)
            elif rng.random() < cfg.fatigued_prob * dt:
                self.enter(FATIGUED, rng, cfg)
        else:
            self.state_timer -= dt
            if self.state_timer <= 0.0:
                self.enter(NORMAL, rng, cfg)

    # ---------------------------------------------------------- 感知
    def perceive(self, now: float, gap: float, dv: float) -> Tuple[float, float]:
        """返回经过反应延迟后的 (gap, dv)。"""
        self.history.append((now, gap, dv))
        if self.delay <= 0.0:
            # 正常状态：向前清理过期样本，返回当前观测
            while len(self.history) > 1:
                self.history.popleft()
            return gap, dv

        cutoff = now - self.delay
        # 保留第一个不早于 cutoff 的样本，丢弃更旧的
        while len(self.history) > 1 and self.history[1][0] <= cutoff:
            self.history.popleft()
        _, g, d = self.history[0]
        return g, d

    @property
    def state_name(self) -> str:
        return STATE_NAMES.get(self.state, "normal")

    @property
    def is_impaired(self) -> bool:
        return self.state != NORMAL
