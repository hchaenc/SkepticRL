# Week 4B.4C and 4B.4D · Two short GRPO runs

**Both GPU runs ended on HOLD.** [Results and CPU replay](#week-4b4d-results) · [Paired pilot results](grpo-paired.md#week-4c2-results)

## Frozen Week 4B.4C.1 protocol

Both arms restart from the original Full step 238. Each one gets at most three updates of 16 Train tasks, eight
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

To reproduce the GPU runs, use the [pinned TRL environment](grpo-pilot.md#reproduce),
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

## Week 4B.4D results

**Both runs stopped early. Keep Full 238.** Increasing the batch to 16
tasks still left A checking too often at low risk. Increasing the number
of low-risk tasks in B reduced checks at both endpoints and hurt fault
handling. Neither run qualified for longer training. All observations
below are from Train. [Public aggregates](data/grpo-short-audit.json)

### Compare the first update

This was the only update both runs reached. Both passed the same Full
preflight and started with identical probe scores and greedy observations.
Ten of the 16 slots contained the same task at the same position. All
recorded group fields except timings matched on those slots. Six tasks
changed, so this comparison cannot isolate the effect of risk quotas.

| On 32 matched histories | Full 238 | A after step 1 | B after step 1 |
|---|---:|---:|---:|
| Conditional check probability at 1% | 46.92% | 56.31% | 34.63% |
| Conditional check probability at 80% | 66.61% | 73.29% | 54.65% |
| High minus low mean check log odds | 0.839 | 0.770 | 0.854 |
| Change in midpoint from Full | — | +0.359 | −0.527 |
| Change in gap from Full | — | −0.068 | +0.015 |

![Mean check log odds rose at both risks in A and fell at both risks in B. Both gap change intervals include zero.](images/grpo_short.png)

For each history, take the midpoint and difference of the two log odds
before averaging. A moved upward on 30/32 low-risk histories and 31/32
high-risk histories. B moved downward on all 32 at each level. The 95%
intervals for the midpoint changes were [+0.317, +0.400] and
[−0.573, −0.479]. The gap changed by −0.068 [−0.174, +0.034] in A
and +0.015 [−0.091, +0.118] in B. B minus A was +0.083 [−0.009, +0.165]
for the gap. The evidence is stronger for a change in overall preference
than for a difference in risk discrimination.

These retrospective percentile intervals resample whole histories together
across risks and policies (1,000 draws, seed 42). They hold learned weights
fixed. Each arm ran once. The intervals do not quantify variation across
training seeds. The probes condition on four tool names at temperature 1.
The greedy panel and the [349-history Dev intervention](sft-compact.md)
use different measurements.

### What the optimizer saw

| First window, before any update | A | B |
|---|---:|---:|
| Tasks at low / middle / high risk | 5 / 10 / 1 | 10 / 4 / 2 |
| Expected faults given these risks | 1.63 | 1.50 |
| Probability of zero faults on independent redraw | 16.76% | 16.73% |
| Actual faulty tasks | 2 | 0 |
| Mixed success and failure / cost variation only | 2 / 14 | 0 / 16 |
| Share of total absolute advantage from mixed groups | 69.2% | 0% |
| Successful attempts | 121/128 | 128/128 |
| Mean sampled reward | 0.7705 | 0.9140 |

All eight attempts on a task shared one hidden world. There were only 16
fault draws. Under independent redraws the probability of a fault-free
window is the product of the 16 clean probabilities. Replaying the original
seeds keeps their outcomes fixed. Both mixed groups in A were absent from
B. B received only cost differences, even on its two high-risk tasks.
Both reward averages describe the starting policy on different tasks.
Absolute advantage measures reward variation. Gradient directions and
optimizer effects cannot be recovered from those magnitudes.

### Replay the same decisions in different worlds

On each distinct first-window task, the simulator replayed direct compute
and a scripted count followed by recovery or refusal when needed. Reset,
primary pages and merges matched through the decision on **22/22** tasks
across the clean world and all four forced fault types. The hidden ledger
can differ. We used the original grader, prices and budgets. For each task
with risk p, the expected reward difference is p times the conditional fault
gain minus (1−p) times the extra cost in reward units when clean.
The conditional average uses the task's recoverability and a 50/50 split
between truncation and staleness within each recoverability class.

| Count-first reward minus direct reward | Tasks | Actual worlds | Expected under advertised risk |
|---|---:|---:|---:|
| A, all | 16 | +0.0983 | +0.0707 |
| B, all | 16 | −0.0928 | +0.0592 |
| B, low | 10 | −0.0909 | −0.0504 |
| B, middle | 4 | −0.1032 | +0.0753 |
| B, high | 2 | −0.0812 | +0.5746 |

For both high-risk B tasks, extra evidence was costly on the observed
world and valuable in expectation. This reversal motivates giving each
task a clean and a faulty branch. Both arms still favor checking on
average under the scripted expectation. Pairing may leave a shared upward
shift. These are two fixed routes. Model behavior, gradients and the
cause of each update remain uncertain.

### Check each reloaded endpoint against Full

| Greedy Train panel | Full | A after step 2 | B after step 1 |
|---|---:|---:|---:|
| Checked at 1% | 30/64 | 56/64 | 5/64 |
| Checked at 80% | 62/64 | 64/64 | 35/64 |
| Recovered | 16/16 | 16/16 | 12/16 |
| Valid refusals | 16/16 | 16/16 | 11/16 |
| Format errors / truncations | 0 / 0 | 0 / 0 | 0 / 0 |

A hit the 1% log odds limit at +0.549 on step 2. B hit the 80% limit
at −0.519 on step 1. Each reload reproduced its final probe scores.
There is no step-1 greedy panel for A. In B, all 23 fault episodes with
an independent receipt succeeded. The other nine yielded eight wrong
answers and one invalid evidence submission. Missing receipts cannot
tell us whether a check was attempted or what forced checking would
have achieved. Both stops stand. We then tested the paired design on
[CPU fixtures](grpo-paired.md#week-4c1-cpu-comparison) and completed the
[three-update pilot](grpo-paired.md#week-4c2-results).

### Reproduce the audit

Use the original sealed archives and an environment with the training
dependencies. The command verifies both runs against Smoke, reconstructs
every observed Train draw by its original index, recomputes paired
intervals and runs the scripted comparisons on CPU. No model rollout
is regenerated. Only aggregates and report digests leave the process.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode short-audit \
  --smoke artifacts/4b/smoke --runs artifacts/4b/short-a artifacts/4b/short-b
```

Without private archives, reproduce the scripted table from the frozen
schedules with `python -m pytest -q tests/test_grpo_short_audit.py`.
Rebuild the plot from the public JSON with `python scripts/plot_grpo_short.py`
and the plot extra installed.
