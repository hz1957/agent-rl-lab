# Code Agent RL difficulty scheduling experiments

`qbrl/scheduler.py` implements Thompson sampling and the uniform and dynamic sampling baselines.
`qbrl/sim.py` compares them on a toy learner with a 4 × 3 difficulty grid. The recorded results
in `results/` measure simulated learning on that grid.

Run from this directory with pytest installed.

```bash
python -m pytest -q
python -m qbrl.sim --eta 0.02
```

The [Code Agent RL project plan](../CODE_AGENT_RL_PROJECT.md) describes how the scheduler will be evaluated on real rollouts.

## Scheduler

In GRPO the advantage is `A_i = (r_i - mean(r)) / std(r)`. If all `G` rollouts for a prompt agree, `std = 0`
and the group contributes no gradient. With success probability `p` the chance that a group is informative is

    u(p) = 1 - p^G - (1 - p)^G        (G = 8: u(0.02) = 0.15, u(0.1) = 0.57, u(0.5) = 0.99)

`ThompsonScheduler` keeps a Beta(alpha, beta) posterior of the current success probability for each cell.
For every group it draws `p~` from each posterior and trains on the cell with the largest `u(p~)`. Counts are
multiplied by `gamma` (0.98) at every optimiser step, because the policy improves and `p` drifts; unvisited
cells therefore drift back to the prior and get re-checked. `uniform_frac` (0.1) mixes in uniform sampling so
mastered cells are still sampled occasionally.

Unit tests: with fixed true success rates the scheduler puts over 80% of groups on the one cell with p = 0.5
(about 91% measured); after the environment changes it moves to the newly learnable cell within 100 steps; with
`gamma = 1` it adapts more slowly than with `gamma = 0.98`.

DAPO-style dynamic sampling reaches the same goal after the fact: it generates all rollouts and discards
zero-variance groups. The scheduler tries to avoid generating them.

## Toy results (sanity check, not evidence)

`sim.py` trains a toy learner whose success on cell c is `sigmoid(skill_c - difficulty_c)`. An informative
group raises skill on its cell and, with a decaying kernel, on neighbouring cells. An all-equal group teaches
nothing. This assumption is exactly what the scheduler exploits, so a win here is expected. 30 paired seeds,
G = 8, budget 6000 rollouts, mean success over the 12 cells, Thompson minus uniform with 95% CI. The learning
rate `eta` was swept rather than tuned:

| eta | rollouts | uniform | dyn. sampling | thompson | TS - uniform |
|---|---|---|---|---|---|
| 0.01 | 1500 | 0.325 | 0.326 | 0.354 | +0.029 ± 0.002 |
| 0.01 | 3000 | 0.417 | 0.415 | 0.469 | +0.051 ± 0.005 |
| 0.01 | 6000 | 0.609 | 0.609 | 0.669 | +0.060 ± 0.007 |
| 0.02 | 1500 | 0.410 | 0.412 | 0.454 | +0.043 ± 0.005 |
| 0.02 | 3000 | 0.604 | 0.598 | 0.648 | +0.044 ± 0.008 |
| 0.02 | 6000 | 0.853 | 0.853 | 0.894 | +0.041 ± 0.007 |
| 0.04 | 1500 | 0.587 | 0.587 | 0.623 | +0.036 ± 0.009 |
| 0.04 | 3000 | 0.849 | 0.841 | 0.868 | +0.019 ± 0.009 |
| 0.04 | 6000 | 0.970 | 0.971 | 0.989 | +0.019 ± 0.003 |
| 0.08 | 1500 | 0.831 | 0.832 | 0.834 | +0.003 ± 0.013 |
| 0.08 | 3000 | 0.969 | 0.964 | 0.988 | +0.019 ± 0.004 |
| 0.08 | 6000 | 0.992 | 0.993 | 0.996 | +0.003 ± 0.001 |

At `eta = 0.25` the learner saturates and the comparison is uninformative; the early checkpoint there favours
uniform (750 rollouts: uniform 0.913, Thompson 0.894, difference -0.019 ± 0.016). Dynamic sampling matches
uniform at equal rollouts because discarded groups taught nothing in either case. Raw results are in `results/`.
