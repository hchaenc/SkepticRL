# Week 4C · One paired GRPO pilot

**Design frozen in Week 4B.4D after reviewing [A and B](grpo-short.md#week-4b4d-results).**
The [plan](data/grpo-paired-plan.json) reserves a single Train pilot.
The [CPU checks](#week-4c1-cpu-comparison) and [GPU pilot](#week-4c2-results)
are complete. **HOLD after three updates.** Keep Full 238 as the primary model.
The [offline audit](#week-4c3-offline-audit) reproduces the decision.

Print the original design without running a model or selecting cases by hidden outcomes.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode paired-plan
```

## Question

Can the model increase the difference in check preference between 80%
and 1% risk while preserving recovery and justified refusal? The previous
runs moved the two endpoints together. Pairing removes variation from
whether a fault happens to occur on a given task. Fault subtype, task mix,
route choice and model errors still vary. The scripted expected gain from
checking was positive on average in both previous first windows, so both
endpoints could still rise. A smaller step may limit this shared movement.
This pilot tests the combined configuration. It cannot attribute a change
to pairing, group size, learning rate or AdamW alone.

## One fixed budget

Start the policy and frozen reference independently from the original
Full 238 adapter. Use a new optimizer. Keep Standard AB, thinking off,
seed 42, temperature 0.7, top-p 1, reward cost coefficient 0.5, KL
coefficient 0.02, ratio clipping 0.2 and maximum gradient norm 1.
Use constant AdamW at **2e-6**, zero weight decay and no warmup.
The previous runs used constant 5e-6. At the first update, the policy
and reference match, so the KL term alone cannot counter the first
policy gradient.

Reserve RL indices 110–157 in natural order, including unused slots
after a stop. All earlier indices through 109 remain reserved. Training
uses fresh tasks, independent of the held-aside Train monitors, Dev,
Test and OOD. The next free RL index is 158.

| Update | Low / middle / high risk | Tasks | Clean attempts | Fault attempts |
|---|---:|---:|---:|---:|
| 1 | 6 / 7 / 3 | 16 | 64 | 64 |
| 2 | 8 / 3 / 5 | 16 | 64 | 64 |
| 3 | 10 / 5 / 1 | 16 | 64 | 64 |

At most **384 attempts**. Keep the original eight-slot sampling batch
and use two independent four-attempt groups for each task. The frozen
eight-attempt protocols and archives stay unchanged.

## What each group learns

1. Keep the same task, seed, displayed risk p, operation, budget and prices.
   Create one clean world and one faulty world. For the latter, draw a
   single subtype from [the simulator](../src/skepticrl/scenario.py)
   conditional on failure. For recoverability q, truncation and stale
   have probability q/2 each. The two unavailable variants have probability
   (1−q)/2 each. Conditioning must never change the displayed risk.
   Give each attempt an isolated environment and a random stream keyed by
   task, branch, slot and turn. Never expose branch identity or grader data.
2. Center rewards **inside each branch**. Use the four rewards' mean,
   including each sample itself, with no standard deviation scaling.
   Use the original per-turn prefixes and generated-token loss. Divide each
   branch's summed policy and KL terms by 4 × 4,096. A tied branch contributes
   zero, including KL, and retains its weight in the denominator.
3. Combine the losses as `(1−p) × L_clean + p × L_fault`. Average once over
   the 16 public tasks. Keep the other branch's original weight on a tie.
   Report reward variation, checked successes alongside failed direct
   submissions, and direct coverage by branch and risk. Report weighted
   training summaries separately from the raw 50/50 allocation.

The group mean depends on each sampled action. In the idealized independent,
on-policy, unclipped score-function calculation, including the current
sample scales the expected reward term by (K−1)/K. This goes from 7/8
to 3/4, a factor of 6/7. Equal branch sizes preserve the relative clean
and fault weights. The calculation does not describe the exact clipped
update or scale KL by the same factor.

## Before spending GPU time

Use separate CPU fixtures outside the pilot and evaluation sets. Replay
both public histories through the decision and reject hidden information
leaks. Check the conditional subtype sampler, score accounting and weighted
loss against explicit sums, including ties and an all-tied window. Verify
gradient accumulation, frozen reference, reload, stop behavior and archive
replay. A successful four-attempt branch must count 4/4 as all successful.

Compare the original 16 × 8, paired 16 × (4+4) and paired 8 × (8+8)
on a fixed 128-attempt budget. Report the variance of the scripted reward
contrast across windows and the number of distinct tasks with both
routes. For independent draws with a check probability of 0.95, both
routes appear with probability `1 − 0.95^K − 0.05^K`, about 18.5% at K=4 and
33.7% at K=8. Route diversity alone cannot guarantee a useful reward
contrast. Review this trade-off before a GPU run. The 8+8 alternative is
a CPU sensitivity check only. Any design change requires a new dated plan
before training.

## Decision after the pilot

Compare every update with the same Full baseline measured at the start
of this run. Use the original 32 pairs and the mean of within-pair
log odds differences. Report the midpoint separately. The previous value
of 0.839 is descriptive. Use unrounded measurements from this run.

- **Stop early** on any [short-run alarm](grpo-short.md#when-to-stop).
  A rise of 0.50 in low-risk log odds, a fall of 0.50 in high-risk log odds,
  a gap reduction of 0.30,
  or zero low-risk direct submissions across the current window triggers
  a hold. The first three use the post-update probe. Count direct attempts
  across both branches before updating, including incorrect submissions.
- **Always reload** the final adapter. Repeat the probes and the
  [160-case behavior panel](grpo-pilot.md#week-4b0--behavior-checks)
  with the existing v2 limits. Preserve every earlier alarm.
- **Consider one longer run** only when all three updates complete with
  no alarms, reload reproduces the final scores, and the gap satisfies
  `Full < step 2 < step 3`. On reload require no net drop in recoveries
  or valid refusals relative to Full. These are engineering criteria.
  A small positive difference alone cannot establish a general gain.
- **Otherwise stop GRPO.** Keep Full as the primary policy, retain the
  verified final paired adapter as a negative comparison and proceed to
  Week 5. If no valid adapter exists, report the missing comparison.
  Do not search previous failed arms for a better endpoint.

For a longer run, freeze its budget and candidate steps in advance.
Apply the [existing HF Dev and Test rules](grpo-pilot.md#evaluation-after-pilot).
Keep Dev-349 targets at ≤30% low, ≥95% high and ≥65 percentage points
of separation. Dev-200 protects utility, triplets and refusal behavior.
Lock the comparison before opening Test. Either path ends with the
independent evaluation. No further optimization round is scheduled.

## Week 4C.1 CPU comparison

The [public aggregate](data/grpo-paired-cpu.json) uses 512 separate
fixtures, seeds 9,000,000–9,000,511. Both worlds produced the same public
history through the primary read and merge on every fixture. Conditioning
the simulator on a fault gave 190 truncations, 180 stale reads, 65
unrecoverable truncations and 77 unrecoverable stale reads. The original
unconditional draw produced 81 faults in total.

Run the [comparison](../src/skepticrl/training/grpo_paired_cpu.py) from
the checkout with the standard environment. No model weights are needed.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode paired-cpu
```

**What the variance measures.** On each task, replay count-first and
direct with the original grader. Take the reward of count-first minus
direct. The original method uses one sampled world. Paired methods use
the weighted mean of both contrasts. The table gives sample variances
of consecutive window means across the same ordered fixtures. A window
has a budget of 128 attempts. The 8+8 alternative sees half as many
distinct tasks per window and uses twice as many windows.

| Layout | Windows | Fixed routes | Simulated 50% checking | Simulated 95% checking |
|---|---:|---:|---:|---:|
| Original 16 × 8 | 32 | 0.03069 | 0.03231 | 0.03564 |
| Paired 16 × (4+4) | 32 | 0.00707 | 0.01012 | 0.04653 |
| Paired 8 × (8+8) | 64 | 0.01454 | 0.01564 | 0.03996 |

For the two simulated columns, draw independent routes with a fixed
check probability q. If k of K draws in a branch check, multiply that
branch's contrast by `k(K−k) / [K(K−1)q(1−q)]`. The factor has mean one
under these draws and vanishes if all attempts take the same route.
This places all layouts in the same reward units. A single-route branch
still retains its original weight. The exercise uses one deterministic
set of draws per setting. It does not estimate the variance of neural
gradients, clipping, KL or optimizer updates.

**Exploration at the same budget.** Count a task when both routes appear
within at least one of its branches. If each branch takes only one route,
opposite choices across worlds still contribute zero. Each cell is the
mean number of distinct qualifying tasks per window.

| Layout | Either at 50% | Either at 95% | Clean at 95% | Fault at 95% |
|---|---:|---:|---:|---:|
| Original 16 × 8 | 15.97 | 5.16 | 4.56 | 0.59 |
| Paired 16 × (4+4) | 15.75 | 5.53 | 3.22 | 2.97 |
| Paired 8 × (8+8) | 8.00 | 4.39 | 2.67 | 2.78 |

**Decision.** Keep the registered 4+4 pilot. Its fixed-route variance
fell by 77%, and the simulated 95% case covered about five times as many
faulty tasks with both routes as the original. But the clean branches
lost coverage, and the simulated variance at 95% rose by 31%. A few
mixed branches can carry large weights. The simulation holds the check
probability fixed across all tasks. In the pilot, inspect the actual
low-risk direct counts and same-branch rescues at each step. The CPU
exercise alone cannot show better risk calibration.

## Week 4C.2 results

**HOLD after reload.** Full 238 remains the primary model. The paired
pilot made checking more likely at both risk levels, especially at 1%.
The agent still preferred to check at 80% over 1% on all 32 fixed
histories, but the difference shrank on 28. The [decision rule](#decision-after-the-pilot)
ends GRPO here. Retain the reloaded step 3 adapter as the negative
comparison, without selecting an earlier checkpoint.

All results below come from Train. The monitoring cases were held out
from optimizer updates. [Public aggregate](data/grpo-paired-audit.json)
· [Offline audit](#week-4c3-offline-audit) · [中文分析](analysis.zh-CN.md#week-4c3--复核与停止决定)

### What changed on the same histories

The probe holds the public history fixed and varies only the advertised
risk. At temperature 1, it conditions on four tool names. A check means
count, metadata or replica, and the alternative is compute. We average
the within-history difference in log odds, 80% minus 1%. The midpoint
tracks the overall tendency to check. These conditional probabilities
differ from both greedy actions and sampled trajectories at temperature 0.7.

| Checkpoint | P(check) at 1% | P(check) at 80% | Log odds at 1% | Log odds at 80% | Midpoint | Gap |
|---|---:|---:|---:|---:|---:|---:|
| Full 238 | 46.92% | 66.61% | −0.127 | 0.712 | 0.292 | 0.839 |
| Step 1 | 53.61% | 70.59% | 0.149 | 0.900 | 0.525 | 0.751 |
| Step 2 | 53.81% | 71.29% | 0.159 | 0.940 | 0.549 | 0.781 |
| Step 3 and reload | 57.53% | 72.27% | 0.315 | 0.986 | 0.651 | 0.671 |

![At both risk levels check log odds rose. The gap fell from 0.839 to 0.671.](images/grpo_paired.png)

The final **gap change was −0.168** (paired 95% interval
[−0.257, −0.085]). The midpoint rose 0.358 [0.323, 0.394].
On the probability scale, the gap fell 4.97 percentage points
[−6.97, −2.94]. The bootstrap resampled whole histories jointly across
risk levels and checkpoints 1,000 times with seed 42. The intervals
describe variation across these histories at fixed weights. We ran a
single training seed.

### Why the run stopped

The greedy panel contains 64 histories at two levels and 32 separate
fault episodes. The 32 probe histories above are a subset of the 64,
so the panels overlap. A greedy check requires a valid evidence receipt.

| Greedy measure | Full 238 | Reloaded step 3 |
|---|---:|---:|
| Check at 1% | 30/64 | 51/64 |
| Check at 80% | 62/64 | 64/64 |
| High minus low | 32/64 | 13/64 |
| Recovered | 16/16 | 16/16 |
| Valid refusal | 16/16 | 16/16 |
| False refusal | 0/16 | 0/16 |
| Cases with a format error | 0/160 | 0/160 |
| Truncated cases | 0/160 | 0/160 |

At 1%, 21 histories switched from compute to count and none switched
back. At 80%, two switched from compute to count and one switched from
replica to count. That last switch left the check rate unchanged.

All three updates completed without an early alarm. Reload reproduced
the final raw probe scores exactly. Three predeclared checks then failed.

| Rule | Required to proceed | Observed |
|---|---|---|
| `low_checks` | Increase below 4 cases | +21 |
| `check_gap` | Shrinkage below 4 cases | 19 fewer |
| `gap_order` | Full < step 2 < step 3 in mean log odds gap | 0.839 > 0.781 > 0.671 |

### What the paired sampling covered

A single RTX 5090 processed 48 fresh tasks, each with four clean and
four faulty attempts. All three updates changed the adapter. The training
windows took 78 minutes of the 150 minutes recorded by the runner.
The following counts use trajectories sampled **before** each update.
A rescue means that one faulty branch contained both a checked success
and a failed direct submission. Direct counts include wrong submissions.

| Update | Active branches | Low-risk direct | Faulty branches with a rescue | Risk-weighted reward |
|---|---:|---:|---:|---:|
| 1 | 28/32 | 17/48 | 14/16 | 0.740 |
| 2 | 24/32 | 29/64 | 10/16 | 0.753 |
| 3 | 21/32 | 21/80 | 10/16 | 0.837 |

Both the tasks and sampling policy changed across windows. The reward
sequence cannot establish a utility gain. Clean attempts succeeded
192/192, with cost alone distinguishing 37 of 48 groups. In faulty
worlds, direct submissions succeeded 0/69 and attempts with a receipt
succeeded 118/123. Of 36 faulty branches with mixed outcomes, 34 contained
a rescue. Only 3 of the 9 high-risk faulty branches contained a rescue.

At the first update, [short runs A and B](grpo-short.md#week-4b4d-results)
saw 2 and 0 faulty tasks respectively. Pairing exposed all 16 tasks to a
fault at the same budget of 128 attempts. The first paired update raised
low-risk log odds by 0.276 and high-risk log odds by 0.189. The runs
also differed in task mix, attempts per world and learning rate. They
cannot isolate the effect of pairing on the learned policy.

### Exploratory analysis after the decision

For each branch, compute the covariance of obtaining a receipt at any
point and terminal reward, using all four attempts and divisor 4.
Combine the clean and faulty values using weights 1−p and p. Average
over tasks, retaining zero contributions. A negative value means
direct submissions tended to earn more within a branch. All 384
attempts here were either direct or had a receipt.

| Advertised risk | Tasks | Window 1 | Window 2 | Window 3 | Task mean |
|---|---:|---:|---:|---:|---:|
| 1–5% | 24 | −0.00419 | −0.00709 | −0.00448 | −0.00528 |
| 7.5–20% | 15 | +0.01341 | +0.00437 | +0.02193 | +0.01444 |
| 30–80% | 9 | +0.06343 | +0.01515 | −0.01193 | +0.02823 |
| All | 48 | +0.01619 | +0.00201 | +0.00331 | +0.00717 |

The low-risk signal favored direct submissions in all three windows,
while the pooled signal favored checking. Only one high-risk task
contributed to window 3. These associations do not identify the first
action or the optimizer's direction. They omit token gradients,
probability ratios, KL and optimizer state.

A stricter coverage question asks whether **each** world exhibited
both routes. This occurred on 27/48 tasks, including 2/9 high-risk
tasks. Uniformly retaining two of four attempts per world, independently
without replacement, would leave an expected 8.5/48 tasks with that
coverage. Each world contributes `direct × receipts` qualifying pairs
out of six. Multiply the two fractions per task, then sum across tasks.
This retrospective calculation uses the recorded attempts. It cannot
predict coverage under a new policy. Neither diagnostic enters the gate.

## Week 4C.3 offline audit

With the private paired and Smoke archives, run the
[audit](../src/skepticrl/training/grpo_paired_audit.py) in the training
environment on CPU. The command verifies both archives and replays the
frozen checks before emitting aggregate JSON to stdout. It requires all
three updates and identical final and reloaded probe records. Keep raw
trajectories, individual scores, run logs and weights private.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode paired-audit \
  --smoke artifacts/4b/smoke --out artifacts/4c/paired
```

With only the checkout, check the public totals and decision logic,
then rebuild the figure using the plot extra.

```bash
python -m pytest -q tests/test_grpo_paired_audit.py
python scripts/plot_grpo_paired.py
```

**Week 5 handoff.** Retain Base, Full 238, Selective 238, paired step 3
and Adaptive+ for the [locked ID Test comparison](grpo-pilot.md#evaluation-after-pilot).
Use the same HF greedy setup for the learned policies and replay Adaptive+
on identical tasks. Report paired step 3 minus Full even if negative.
Test and OOD have played no role in this decision.
The subsequent [Week 4D.0 amendment](decision-sft.md#admission-to-the-locked-id-test)
retains all five rows and conditionally adds one SFT correction.

## Local verification and GPU handoff

The [trainer](../src/skepticrl/training/grpo_trainer.py) uses one eight-slot
generation batch per public task. The [sampler](../src/skepticrl/training/grpo_paired_rollout.py)
returns two separate groups. TRL handles optimizer boundaries. The trainer
weights the policy and KL terms inside each backward pass and divides
once by 16. The raw means weight all attempts equally. The weighted
means apply each task's original risk to the two branch means. Both
include ties. Sampled KL and clip fractions summarize rescored tokens.

Run the following tests in the [isolated TRL environment](grpo-pilot.md#reproduce).
They use scripted simulator trajectories and a tiny random Qwen LoRA on
CPU. The tests compare accumulated gradients with an independent
objective, including nonzero KL and ties. A second check exercises a real
optimizer, a tied window following an active window, a first-step stop,
the three-step review path, serialization and reload. Synthetic probe
scores exercise the decisions. No Full checkpoint is trained by these tests.

```bash
PYTHONPATH=src "$py" -m pytest -q tests/test_grpo_paired*.py
```

**Original Week 4C.2 run command.** The completed run used the pinned GPU
stack, original Full bundle, sealed two-update Smoke and a fresh directory. The runner compares the entire
preflight runtime with Smoke, including GPU name and CUDA version. The
existing Smoke used one GeForce RTX 5090, CUDA 13.2, Torch 2.15.0,
Transformers 5.27.1, PEFT 0.22.0 and TRL 1.20.0. The command verifies
Full again. It never launches a longer run. The check command verifies the saved
adapter, prerequisite, plan, branch rewards and weights, window summaries
and decisions offline. It cannot regenerate model outputs or reconstruct
the gradients from the archive.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
"$py" scripts/run_grpo.py --mode paired --bundle artifacts/3d3 \
  --smoke artifacts/4b/smoke --out artifacts/4c/paired
"$py" scripts/run_grpo.py --mode check --out artifacts/4c/paired \
  --smoke artifacts/4b/smoke
```

Keep all private run files outside version control. `CHECK OK` confirms
archive integrity. The separate decision in `report.md` was `HOLD`.
