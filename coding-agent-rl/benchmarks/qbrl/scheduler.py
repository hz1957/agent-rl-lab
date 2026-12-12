"""Difficulty schedulers for GRPO.

Why: with group size G and success probability p on a prompt, GRPO's group-normalised advantage
A_i = (r_i - mean) / std is identically zero when all G rollouts agree. The probability that a
group carries any gradient signal is

    u(p) = 1 - p^G - (1 - p)^G        (u(0.5) ~ 0.99 for G = 8, u(0.1) ~ 0.57, u(0.02) ~ 0.15)

The environment has a grid of difficulty cells. The scheduler keeps a discounted Beta posterior over
each cell's current success probability, draws p~ from every posterior (Thompson sampling) and picks the
cell with the largest u(p~). Discounting makes the posterior forget, because the policy improves and
p changes while we train.
"""
from __future__ import annotations

import random

CELLS = [(horizon, ambiguity) for horizon in range(1, 5) for ambiguity in range(3)]


def signal_prob(p: float, group_size: int) -> float:
    """Probability that a group of `group_size` Bernoulli(p) rollouts is not all-equal."""
    return 1.0 - p ** group_size - (1.0 - p) ** group_size


class Scheduler:
    name = "base"
    filters_degenerate = False      # True: zero-variance groups are generated, then thrown away

    def begin_step(self) -> None:
        """Call once per optimiser step, before selecting that step's groups."""

    def select(self):
        raise NotImplementedError

    def update(self, cell, successes: int, group_size: int) -> None:
        """Report the outcome of one group of rollouts on `cell`."""


class UniformScheduler(Scheduler):
    name = "uniform"

    def __init__(self, cells=CELLS, rng: random.Random | None = None):
        self.cells = list(cells)
        self.rng = rng or random.Random()

    def select(self):
        return self.rng.choice(self.cells)


class DynamicSamplingScheduler(UniformScheduler):
    """DAPO-style baseline: sample uniformly, discard zero-variance groups after generating them."""
    name = "dynamic_sampling"
    filters_degenerate = True


class ThompsonScheduler(Scheduler):
    name = "thompson"

    def __init__(self, cells=CELLS, group_size: int = 8, gamma: float = 0.98,
                 prior: tuple[float, float] = (1.0, 1.0), uniform_frac: float = 0.1,
                 rng: random.Random | None = None):
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.cells = list(cells)
        self.group_size = group_size
        self.gamma = gamma
        self.prior = prior
        self.uniform_frac = uniform_frac    # exploration floor; also protects cells that were mastered
        self.rng = rng or random.Random()
        self.succ = {c: 0.0 for c in self.cells}
        self.fail = {c: 0.0 for c in self.cells}

    def begin_step(self) -> None:
        for c in self.cells:
            self.succ[c] *= self.gamma
            self.fail[c] *= self.gamma

    def posterior(self, cell) -> tuple[float, float]:
        return self.prior[0] + self.succ[cell], self.prior[1] + self.fail[cell]

    def posterior_mean(self, cell) -> float:
        a, b = self.posterior(cell)
        return a / (a + b)

    def select(self):
        if self.rng.random() < self.uniform_frac:
            return self.rng.choice(self.cells)
        best, best_u = None, -1.0
        for c in self.cells:
            a, b = self.posterior(c)
            u = signal_prob(self.rng.betavariate(a, b), self.group_size)
            if u > best_u:
                best, best_u = c, u
        return best

    def update(self, cell, successes: int, group_size: int) -> None:
        self.succ[cell] += successes
        self.fail[cell] += group_size - successes
