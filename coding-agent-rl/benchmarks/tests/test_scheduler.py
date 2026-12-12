import random
from collections import Counter

import pytest

from qbrl.scheduler import CELLS, DynamicSamplingScheduler, ThompsonScheduler, UniformScheduler, signal_prob
from qbrl.sim import compare, simulate

A, B = (2, 1), (4, 2)


def drive(sched, truth, steps, groups_per_step=16, group_size=8, seed=0, count_from=0):
    """Run the scheduler against a fixed environment; truth(t, cell) is the true success probability."""
    rng = random.Random(seed)
    counts = Counter()
    for t in range(steps):
        sched.begin_step()
        for _ in range(groups_per_step):
            cell = sched.select()
            s = sum(rng.random() < truth(t, cell) for _ in range(group_size))
            sched.update(cell, s, group_size)
            if t >= count_from:
                counts[cell] += 1
    return counts


def test_signal_prob_matches_the_closed_form():
    assert signal_prob(0.0, 8) == 0.0 and signal_prob(1.0, 8) == 0.0
    assert signal_prob(0.5, 8) == pytest.approx(1 - 2 * 0.5 ** 8)
    assert signal_prob(0.1, 8) == pytest.approx(1 - 0.1 ** 8 - 0.9 ** 8)
    assert signal_prob(0.02, 8) == pytest.approx(0.149, abs=1e-3)
    ps = [i / 100 for i in range(1, 100)]
    assert max(ps, key=lambda p: signal_prob(p, 8)) == 0.5
    assert all(abs(signal_prob(p, 6) - signal_prob(1 - p, 6)) < 1e-12 for p in ps)


def test_degenerate_groups_have_zero_advantage_signal():
    """The reason the scheduler exists: all-equal groups give std = 0, hence zero advantages."""
    import statistics
    for rewards in ([1.0] * 8, [0.0] * 8):
        mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
        assert std == 0.0 and all(r - mean == 0.0 for r in rewards)


def test_concentrates_on_the_cell_that_still_teaches():
    truth = lambda t, c: 0.5 if c == A else (0.0 if c[0] >= 3 else 1.0)
    for seed in range(5):
        s = ThompsonScheduler(rng=random.Random(seed))
        counts = drive(s, truth, 150, seed=seed, count_from=50)
        assert counts[A] / sum(counts.values()) > 0.8


def test_moves_on_when_a_cell_is_mastered_and_another_becomes_learnable():
    def truth(t, c):
        if t < 100:
            return 0.5 if c == A else (0.0 if c == B else 1.0 if c[0] < 3 else 0.0)
        return 1.0 if c == A else (0.5 if c == B else 1.0 if c[0] < 3 else 0.0)
    for seed in range(5):
        s = ThompsonScheduler(rng=random.Random(seed))
        counts = drive(s, truth, 200, seed=seed, count_from=150)
        assert counts[B] / sum(counts.values()) > 0.8


def test_without_discounting_the_scheduler_adapts_more_slowly():
    def truth(t, c):
        if t < 100:
            return 0.5 if c == A else (0.0 if c == B else 1.0 if c[0] < 3 else 0.0)
        return 1.0 if c == A else (0.5 if c == B else 1.0 if c[0] < 3 else 0.0)
    share = {}
    for gamma in (0.98, 1.0):
        vals = []
        for seed in range(5):
            s = ThompsonScheduler(gamma=gamma, uniform_frac=0.0, rng=random.Random(seed))
            counts = drive(s, truth, 130, seed=seed, count_from=100)
            vals.append(counts[B] / sum(counts.values()))
        share[gamma] = sum(vals) / len(vals)
    assert share[0.98] > share[1.0]


def test_discounting_returns_unvisited_cells_toward_the_prior():
    s = ThompsonScheduler(gamma=0.9, rng=random.Random(0))
    s.update(A, 0, 8)
    assert s.posterior_mean(A) < 0.15
    for _ in range(100):
        s.begin_step()
    assert s.posterior_mean(A) == pytest.approx(0.5, abs=0.01)


def test_posterior_counts_and_validation():
    s = ThompsonScheduler(gamma=1.0, rng=random.Random(0))
    s.update(A, 3, 8)
    s.update(A, 8, 8)
    assert s.posterior(A) == (1 + 11, 1 + 5)
    with pytest.raises(ValueError):
        ThompsonScheduler(gamma=0.0)


def test_baselines_are_uniform_and_dynamic_sampling_flags_filtering():
    u = UniformScheduler(rng=random.Random(1))
    counts = Counter(u.select() for _ in range(12000))
    assert set(counts) == set(CELLS) and max(counts.values()) < 1.2 * min(counts.values())
    assert DynamicSamplingScheduler().filters_degenerate and not u.filters_degenerate


def test_simulation_is_deterministic_and_dynamic_sampling_pays_for_discards():
    make = lambda rng: ThompsonScheduler(rng=rng)
    c1, a1 = simulate(make, 3, budget=800, eta=0.02)
    c2, a2 = simulate(make, 3, budget=800, eta=0.02)
    assert c1 == c2 and a1 == a2
    _, kept_ds = simulate(lambda rng: DynamicSamplingScheduler(rng=rng), 3, budget=800, eta=0.02)
    _, kept_un = simulate(lambda rng: UniformScheduler(rng=rng), 3, budget=800, eta=0.02)
    assert sum(kept_ds.values()) < sum(kept_un.values())     # same rollouts, fewer usable groups


def test_compare_report_has_every_checkpoint_and_scheduler():
    rep = compare(n_seeds=3, budget=400, eta=0.02)
    assert len(rep["checkpoints"]) == 4
    for row in rep["checkpoints"].values():
        assert {"uniform", "dynamic_sampling", "thompson", "thompson_minus_uniform"} <= set(row)
    for share in rep["allocation_share"].values():
        assert sum(share.values()) == pytest.approx(1.0, abs=0.02)
