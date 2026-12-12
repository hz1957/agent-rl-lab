"""Toy learner for sanity-checking scheduler mechanics. NOT evidence about real training.

Assumptions baked in (they favour any scheduler that avoids zero-variance groups):
  * success probability on cell c is sigmoid(skill_c - difficulty_c);
  * a group with 0 < successes < G raises skill on that cell and, with a decaying kernel, on
    neighbouring cells; a group with all-equal outcomes teaches nothing (the GRPO property);
  * the policy only changes at the end of each optimiser step.
The real test is a GRPO run on the environment; this only checks the allocation behaviour.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter

from .scheduler import CELLS, DynamicSamplingScheduler, ThompsonScheduler, UniformScheduler


class ToyLearner:
    def __init__(self, rng: random.Random, cells=CELLS, init_skill=1.0, eta=0.25, kh=0.6, ka=0.5, noise=0.4):
        self.rng, self.cells, self.eta, self.kh, self.ka = rng, list(cells), eta, kh, ka
        self.difficulty = {c: 1.1 * (c[0] - 1) + 0.9 * c[1] + rng.gauss(0, noise) for c in self.cells}
        self.skill = {c: init_skill for c in self.cells}

    def p(self, c) -> float:
        return 1.0 / (1.0 + math.exp(-(self.skill[c] - self.difficulty[c])))

    def rollout_group(self, c, group_size: int) -> int:
        p = self.p(c)
        return sum(self.rng.random() < p for _ in range(group_size))

    def learn(self, c, successes: int, group_size: int) -> None:
        if 0 < successes < group_size:
            for c2 in self.cells:
                k = math.exp(-(self.kh * abs(c[0] - c2[0]) + self.ka * abs(c[1] - c2[1])))
                self.skill[c2] += self.eta * k

    def mean_success(self) -> float:
        return sum(self.p(c) for c in self.cells) / len(self.cells)


def simulate(make_scheduler, seed: int, budget: int = 6000, group_size: int = 8, groups_per_step: int = 16,
             eta: float = 0.25):
    """Train until `budget` rollouts are spent. Returns (curve [(rollouts_used, mean_success)], allocation)."""
    learner = ToyLearner(random.Random(seed), eta=eta)
    sched = make_scheduler(random.Random(seed + 10_000))
    used, curve, alloc = 0, [(0, learner.mean_success())], Counter()
    while used < budget:
        sched.begin_step()
        batch = []
        while len(batch) < groups_per_step and used < budget:
            c = sched.select()
            s = learner.rollout_group(c, group_size)
            used += group_size
            sched.update(c, s, group_size)
            if sched.filters_degenerate and s in (0, group_size):
                continue                      # generated, paid for, discarded
            batch.append((c, s))
            alloc[c] += 1
        for c, s in batch:
            learner.learn(c, s, group_size)
        curve.append((used, learner.mean_success()))
    return curve, alloc


def value_at(curve, rollouts: int) -> float:
    last = curve[0][1]
    for used, v in curve:
        if used > rollouts:
            break
        last = v
    return last


def t_crit(df: int) -> float:
    """Approximate two-sided 95% t critical value (first-order Cornish-Fisher)."""
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df)


def mean_ci(xs):
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, t_crit(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))


def compare(n_seeds=30, budget=6000, group_size=8, groups_per_step=16, gamma=0.98, uniform_frac=0.1, eta=0.25):
    makers = {
        "uniform": lambda rng: UniformScheduler(rng=rng),
        "dynamic_sampling": lambda rng: DynamicSamplingScheduler(rng=rng),
        "thompson": lambda rng: ThompsonScheduler(group_size=group_size, gamma=gamma,
                                                  uniform_frac=uniform_frac, rng=rng),
    }
    checkpoints = [budget // 8, budget // 4, budget // 2, budget]
    values = {k: {cp: [] for cp in checkpoints} for k in makers}
    alloc = {k: Counter() for k in makers}
    for seed in range(n_seeds):
        for name, make in makers.items():
            curve, a = simulate(make, seed, budget, group_size, groups_per_step, eta)
            for cp in checkpoints:
                values[name][cp].append(value_at(curve, cp))
            alloc[name].update(a)
    report = {"n_seeds": n_seeds, "budget_rollouts": budget, "group_size": group_size, "eta": eta,
              "checkpoints": {}}
    for cp in checkpoints:
        row = {}
        for name in makers:
            m, ci = mean_ci(values[name][cp])
            row[name] = {"mean_success": round(m, 4), "ci95": round(ci, 4)}
        for base in ("uniform", "dynamic_sampling"):
            diffs = [t - b for t, b in zip(values["thompson"][cp], values[base][cp])]
            m, ci = mean_ci(diffs)
            row[f"thompson_minus_{base}"] = {"mean": round(m, 4), "ci95": round(ci, 4)}
        report["checkpoints"][str(cp)] = row
    report["allocation_share"] = {
        name: {f"h{c[0]}a{c[1]}": round(alloc[name][c] / max(1, sum(alloc[name].values())), 4) for c in CELLS}
        for name in makers}
    return report


def format_report(rep: dict) -> str:
    lines = [f"toy learner, {rep['n_seeds']} paired seeds, budget {rep['budget_rollouts']} rollouts, "
             f"G={rep['group_size']}, eta={rep['eta']}  (mean eval success over the 12 cells, +-95% CI)", ""]
    lines.append(f"{'rollouts':>9} | {'uniform':>14} | {'dyn. sampling':>14} | {'thompson':>14} | "
                 f"{'TS - uniform':>16} | {'TS - dyn.samp.':>16}")
    for cp, row in rep["checkpoints"].items():
        def f(x): return f"{x['mean_success']:.3f}+-{x['ci95']:.3f}"
        def d(x): return f"{x['mean']:+.3f}+-{x['ci95']:.3f}"
        lines.append(f"{cp:>9} | {f(row['uniform']):>14} | {f(row['dynamic_sampling']):>14} | "
                     f"{f(row['thompson']):>14} | {d(row['thompson_minus_uniform']):>16} | "
                     f"{d(row['thompson_minus_dynamic_sampling']):>16}")
    lines += ["", "share of kept groups per cell (rows: scheduler; columns: horizon h, ambiguity a)"]
    cells = [f"h{h}a{a}" for h, a in CELLS]
    lines.append(f"{'':>17}" + "".join(f"{c:>7}" for c in cells))
    for name, share in rep["allocation_share"].items():
        lines.append(f"{name:>17}" + "".join(f"{share[c]:>7.2f}" for c in cells))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--budget", type=int, default=6000, help="rollouts")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--eta", type=float, default=0.25, help="learning rate of the toy learner")
    ap.add_argument("--uniform-frac", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = compare(args.seeds, args.budget, args.group_size, gamma=args.gamma, uniform_frac=args.uniform_frac,
                  eta=args.eta)
    print(format_report(rep))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
