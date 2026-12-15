# Choosing teachers for skill demonstrations

**Start with scripted teachers on Train.** In the [100-task Pilot](strong-reference.md), 32B's 66 successes comprised 57 normal tasks, six duplicate cases, two amount conflicts and one truncation. The two conflict recoveries are useful examples of clean backup handling. No successful trajectory showed how to repair a stale source or substantiate a refusal. Keep 32B for comparison. Reconsider additional inference only if a specific skill or execution path is still missing after the rule-based audit.

## What the rules cover

We replayed four candidate policies on each of the 2,000 [balanced SFT tasks](training.md#balanced-sft-cases). Each starts from a fresh reset, sees only public observations and uses the same prices and budget. After termination we require correctness, valid receipts and spend at most twice Verify's cost on that task. Candidates from the same task overlap.

| Rule | Correct with evidence | Removed for cost | Retained | Normal / 667 | Recoverable / 666 | Unavailable / 667 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 834 | 0 | 834 | 667 | 167 | 0 |
| Adaptive+ | 1,626 | 29 | 1,597 | 648 | 541 | 408 |
| Replica First | 2,000 | 420 | 1,580 | 328 | 585 | 667 |
| Verify | 2,000 | 0 | 2,000 | 667 | 666 | 667 |

The cap excluded 449 of 6,460 evidence-valid successes, including 21% of Replica First's. Keep it as a ceiling for expensive examples. It provides no ranking among cheaper paths. Verify passes by construction because it is the reference used to validate the plan. These figures measure available examples. Student performance remains unknown.

## How selection changes the next action

The following two simulations test selection bias. Neither is an approved recipe for labeling autonomous decisions. In these four scripts the first action after reading and merging primary pages is to compute, count independently or read the backup. We classify the last two as **collecting extra evidence first**. A later freshness call is tracked separately. The benchmark's [strict verification metric](../src/skepticrl/evaluation/behavior.py) requires both count and primary freshness.

### Keep Adaptive+ when it passes, otherwise use Verify

| Declared risk | Before filtering | With fallback | Primary freshness with fallback |
|---|---:|---:|---:|
| 1–5% | 196/798 (24.6%) | 519/798 (65.0%) | 323/798 (40.5%) |
| 7.5–20% | 502/603 (83.3%) | 553/603 (91.7%) | 51/603 (8.5%) |
| 30–80% | 589/599 (98.3%) | 589/599 (98.3%) | 29/599 (4.8%) |

![Verify fallback raises low-risk checks from 24.6% to 65.0% and concentrates primary freshness checks in that band.](images/teacher_selection_bias.png)

Of the 403 replacements, 374 failed grading and 29 exceeded the cap. The lowest band accounts for 323 replacements. Only Verify checks primary freshness, so that action inherits the distribution of replacements. At high risk the total number of checks stays constant even though 29 trajectories change.

Removing visible duplicates and conflicts still leaves 125/727 low-risk checks before selection and 448/727 after replacement. Prices, budgets and page shapes vary across risk bands. These comparisons describe how the same candidates change under selection. They cannot establish a causal response to risk or predict student behavior.

### Pool all four candidates, then filter

| Declared risk | Initial pool | Correct with evidence | After cost cap |
|---|---:|---:|---:|
| 1–5% | 1,792/3,192 (56.1%) | 1,792/2,401 (74.6%) | 1,622/2,231 (72.7%) |
| 7.5–20% | 1,708/2,412 (70.8%) | 1,708/2,003 (85.3%) | 1,587/1,882 (84.3%) |
| 30–80% | 1,787/2,396 (74.6%) | 1,787/2,056 (86.9%) | 1,629/1,898 (85.8%) |

Each teacher contributes one candidate per task before filtering. Each surviving candidate has equal weight afterward, so tasks with more survivors count more. Drawing exactly one candidate per task after filtering would weight tasks differently. Both schemes can make costly checks appear attractive at low risk because failed direct paths disappear.

## What the first 120 tasks miss

The first 120 tasks contain 40 cases per class. Fallback raises initial checks from 78 to 102. All 40 correct refusals use `missing_records`. Twenty of these tasks have two stale sources, yet none uses `stale_sources`. The same gap persists across all 2,000 tasks, with **667 missing-record proofs and zero stale-source proofs**.

Verify checks only the primary timestamp. It can still prove a shortfall using an independent count and complete records from both sources. To teach the other proof, add a path triggered by an observed stale primary timestamp. Check the backup timestamp and read both sources to completion when affordable. Cite both receipts for stale timestamps and the complete record evidence. If the backup is current and complete, use it to recover the answer. Never expose the hidden fault label to decide the initial route.

The subsequent [Week 3A pilot](skill-pilot.md) added this timestamp exercise and retained nine dual-timestamp refusals across three risk bands and three page counts. The [Week 3 plan](training.md#week-3-skill-demonstrations) describes the supervision comparison. The same risk and page count can conceal different prices, budgets or visible conflicts. Compare the entire public decision context.

## Reproduction

From the repository root after [local installation](../README.md#try-it-locally), run the audit on CPU. It regenerates the task plan in a temporary directory, checks the reference path and collects aggregates only.

```bash
python scripts/teacher_audit.py --out-dir artifacts/teacher-check
cmp docs/data/teacher-coverage.json artifacts/teacher-check/teacher-coverage.json
cmp docs/data/teacher-selection.json artifacts/teacher-check/teacher-selection.json
```

[Retained candidates](data/teacher-coverage.json) · [Risk bands, individual levels and refusal proofs](data/teacher-selection.json) · [Audit code](../scripts/teacher_audit.py)

The default output directory is `docs/data`. The two reports must share the same plan digest. Pairs in the selection report give the number of initial checks and the relevant population. The 120-task section overlaps the 2,000-task section. No model weights or Dev trajectories enter this audit.
