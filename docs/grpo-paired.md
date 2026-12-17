# Week 4C · One paired GRPO pilot

**Design frozen in Week 4B.4D after reviewing [A and B](grpo-short.md#week-4b4d-results).**
The [plan](data/grpo-paired-plan.json) reserves a single Train pilot.
The trainer and [local checks](#week-4c1-cpu-comparison) are complete.
The GPU pilot is pending. Print the design without running a model or
selecting cases by hidden outcomes.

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

**Week 4C.2 only.** Use the pinned GPU stack, original Full bundle, sealed
two-update Smoke and a fresh directory. The runner compares the entire
preflight runtime with Smoke, including GPU name and CUDA version. The
existing Smoke used one GeForce RTX 5090, CUDA 13.2, Torch 2.15.0,
Transformers 5.27.1, PEFT 0.22.0 and TRL 1.20.0. The command verifies
Full again.
It never launches a longer run. The check command verifies the saved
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
archive integrity. Read the separate `HOLD` or `REVIEW` decision in
`report.md` before considering further training.
