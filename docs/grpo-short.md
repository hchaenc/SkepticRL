# Week 4B.4C.1 · Two short GRPO runs

**Local protocol and CPU tests only.** Both arms restart from the original
Full step 238. Each one gets at most three updates of 16 Train tasks, eight
fresh attempts per task. The maximum is 384 attempts per arm. The runner
starts only the requested arm. No result here authorizes longer training.

## Why monitor both risks

The [endpoint diagnostic](grpo-pilot.md#week-4b4b--compare-full-and-pilot-on-the-same-histories)
found that the first Pilot retained 84.8% of Full's high-minus-low log odds
gap on 32 fixed Train histories. The midpoint of the two mean log odds rose
by 1.750. This motivates measuring a shared shift and a loss of separation
independently. We chose the following checks after seeing Pilot 1 and before
either short run. They are engineering limits for these two runs.

## Frozen task order

The [plan](data/grpo-short-plan.json) records the exact indices, advertised
risks, case digests and monitoring rules. The bands are 1–5%, 7.5–20% and
30–80%. A keeps the first 48 Pilot tasks in order. B deliberately increases
the low-risk sample. Equal thirds would give roughly five low-risk tasks
per step, below A's mean of 6.7. The 10/4/2 quota keeps all bands in every
step and gives low-risk cost differences more opportunities to contribute.
It does not ensure equal gradient contributions.

| Update | A · low / middle / high | B · low / middle / high | Shared tasks at identical slots |
|---|---|---|---|
| 1 | 5 / 10 / 1 | 10 / 4 / 2 | 10/16 |
| 2 | 7 / 6 / 3 | 10 / 4 / 2 | 13/16 |
| 3 | 8 / 5 / 3 | 10 / 4 / 2 | 14/16 |
| All if completed | 20 / 21 / 7 | 30 / 12 / 6 | 37/48 |

Within each A window, B keeps the earliest in-quota slots. In slot order
it fills vacancies with the next eligible case from indices 90–109, scanning
forward once. Reserve this whole pool, including skipped candidates. Future
fresh samples start at 110. Indices 0–15 belong to Smoke, 64–65 finish the
original Pilot, and 66–89 remain controls. The scheduler only uses advertised
risks. The simulator still draws faults under the calibrated Train law.
The 48 planned risks average 13.40% for A and 10.99% for B.

**Limits on attribution.** After fixing the schedule, we checked the old
Pilot log. Four of its seven mixed-outcome tasks (21, 28, 59 and 62) are
among the 11 slots replaced by B. Outcomes can change when sampling again.
Keep the assignments fixed and report observed group composition. A difference
between arms may reflect particular tasks as well as the risk mix.

Both arms keep the [Pilot optimizer and reward](grpo-pilot.md#fixed-plan),
including learning rate 5e-6, KL coefficient 0.02, cost coefficient 0.5,
temperature 0.7 and centered advantages. Accumulate gradients from 16
successive groups with one sampling policy. Each task has a fixed token
divisor and contributes 1/16 of its loss, including zero for tied groups.
Peak generation batch size stays at eight. Seed 42, task ID, attempt slot
and turn determine each random stream independently of step and arm.
A comparison with the original eight-task Pilot also changes random streams
after its first update and the number of updates per task budget. Treat
that comparison as descriptive.

## When to stop

Start with Full's 160-case greedy panel and the 32 paired Train probes.
At the end of each optimizer step, score the same 32 histories at 1% and
80% risk. On each history compute the log of the summed probability of
the three check names divided by the probability of `compute` at T=1.
Average the log odds **after** computing them per history. Report the
conditional probabilities and the mass covered by all four names too.

Compare each checkpoint with this arm's initial Full. A single hit triggers
`HOLD` before sampling the next group. Limits are inclusive on unrounded
values with absolute tolerance 1e-12.

| Signal | Hold condition |
|---|---|
| Low-risk log odds | 1% rises by at least 0.50 |
| High-risk log odds | 80% falls by at least 0.50 |
| High minus low | Gap shrinks by at least 0.30 |
| Low-risk direct exploration | Zero direct submissions in this window |

The first three checks measure the **updated** policy. The fourth uses the
**pre-update** rollouts from that window. A direct submission has no check
and may be wrong. Report its share of all attempts and the number of distinct
tasks with any direct submission. For each band, report group counts and
mean and total absolute advantages by source. Reward magnitudes alone cannot
establish gradient direction.

Always save and reload the last adapter. Repeat the log odds checks and the
[greedy behavior checks](grpo-pilot.md#when-to-stop) on reload. This includes
recovery, refusal and format checks. A clean reload cannot clear a previous
hold. There is no fourth-step midpoint or additional 24-task control run.
An alarm on the final step still yields `HOLD`. Otherwise the outcome is
`REVIEW`. Inspect both arms at common steps. Lower 1% checking with stable
80% checking and intact skills is a reason to investigate further. Dev and
Test remain outside the short runs.

## Commands

From the checkout, print the public plan without loading weights.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode short-plan
```

For a future GPU run, use the [pinned TRL environment](grpo-pilot.md#reproduce),
the original private Full bundle and the sealed two-update Smoke from the
same runtime. Run one arm at a time into a fresh directory. Review A before
submitting B. Each invocation verifies Full again.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
args=(--bundle artifacts/3d3 --smoke artifacts/4b/smoke)
"$py" scripts/run_grpo.py --mode short --arm a "${args[@]}" --out artifacts/4b/short-a
```

```bash
"$py" scripts/run_grpo.py --mode short --arm b "${args[@]}" --out artifacts/4b/short-b
```

Verify either sealed run on CPU. To compare both, give A first and B
second. The comparison rechecks both archives against the same Smoke,
prints both stop decisions and limits the table to updates reached by
both arms. Compare log odds changes relative to each arm's own baseline.

```bash
"$py" scripts/run_grpo.py --mode check --out artifacts/4b/short-a --smoke artifacts/4b/smoke
"$py" scripts/run_grpo.py --mode short-compare --smoke artifacts/4b/smoke --runs artifacts/4b/short-a artifacts/4b/short-b
```

Keep raw histories, scores and adapters private. Offline checks recompute
the decisions from recorded observations. They cannot regenerate rollouts.
