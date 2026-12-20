# ID Test · When does another check pay off?

[Five-policy tables](id-test-tables.md) · [Public aggregates](data/id-test-results.json) · [Frozen plan](data/id-test-plan.json) · [Reproduce the results](#reproduce-the-results)

**Paired GRPO solved 126 more tasks than Full 238. Only 10 of those gains
entered deployment utility.** On the 1,000 deployment tasks, the agent spent
12.8% more on tools. The extra checks on clean tasks cost slightly more in
reward than the ten additional successes earned.

The [prespecified comparison](final-evaluation.md) was **Paired GRPO step 3
minus Full 238**. The mean utility difference was **−0.0028** with a paired
95% bootstrap interval of **[−0.0119, +0.0080]**. The data support a gain in
task success. They leave the direction of the utility change uncertain.

![Five policies on ID Test. Paired GRPO increased success by 5.7 percentage points and complete triplets by 19.3 points relative to Full. Adaptive+ earned the highest deployment utility.](images/id_test.png)

## Five policies on the same tasks

Full 238 remains the primary model. The [Dev decision](decision-evaluation.md#week-4d5-decision-and-week-5-handoff)
excluded both SFT continuations. The [paired pilot](grpo-paired.md#week-4c2-results)
stopped after three updates and retained its last checkpoint for this comparison.
Opening Test results did not change those decisions.

| Policy | All successes / 2,200 | Complete triplets / 300 | Deployment successes / 1,000 | Mean deployment cost | Deployment utility [95% CI] |
|---|---:|---:|---:|---:|---:|
| Base | 1,479 | 0 | 796 | 2.897 | 0.551 [0.499, 0.601] |
| Full 238 | 2,057 | 235 | 987 | 9.361 | 0.795 [0.778, 0.812] |
| Selective 238 | 1,556 | 79 | 798 | 2.485 | 0.560 [0.510, 0.611] |
| Paired GRPO step 3 | 2,183 | 293 | 997 | 10.561 | 0.792 [0.781, 0.804] |
| Adaptive+ | 2,156 | 282 | 992 | 8.307 | 0.820 [0.805, 0.834] |

A successful episode ends in a correct answer with valid evidence or a
justified refusal. A triplet passes only when the policy succeeds in the
clean, recoverable and unavailable versions of the same problem. We report
the fraction of complete triplets as PDSR.

The [benchmark](benchmark.md#frozen-design) combines 900 triplet members,
300 tasks with observable faults or clean controls, and 1,000 deployment
tasks. The deployment track assigns 100 tasks to each of ten risk levels
and draws faults at the stated risk. It realized 203 faults. Only this
track contributes to utility, which includes failures. Tool costs here are
simulator units per deployment task. The [full tables](id-test-tables.md)
also report mean cost over the deliberately fault-heavy 2,200-task mix.

- **Base** succeeded on 794/797 clean deployment tasks and 2/203 faulty
  ones. It made no justified refusals in 362 unavailable cases.
- **Full 238** succeeded on 190/203 faulty deployment tasks. Its utility
  gain over Base was +0.2444 [+0.2040, +0.2855].
- **Selective 238** masked optional route choices during supervision.
  Like Full, it recovered from 200/200 observable faults. It obtained extra
  evidence on just 1/1,000 deployment tasks and succeeded on 1/203 faulty
  ones. Recovery after a visible problem and proactive checking separated
  sharply in this experiment.
- **Paired GRPO** preserved all 2,057 successes of Full. It improved overall
  success by 5.7 percentage points [+4.5, +6.9] and PDSR by 19.3 points
  [+15.0, +23.7]. Valid refusals increased from 292 to 354 out of 362.
  Both policies had zero refusals on 1,838 answerable tasks.
- **Adaptive+** is a [rule using public risk, cost and budget](environment.md#executable-baselines).
  It earned the highest deployment utility. Its paired advantages over
  Full and GRPO were +0.0251 [+0.0137, +0.0364] and +0.0279 [+0.0179, +0.0378].

## Why task success and utility diverged

The following breakdown is **post hoc**. It reconciles the original scores
without changing the reward, the checkpoint or the primary comparison.

| Track | Both succeeded | GRPO only | Full only | Both failed |
|---|---:|---:|---:|---:|
| Matched tasks | 770 | 116 | 0 | 14 |
| Observable tasks and controls | 300 | 0 | 0 | 0 |
| Deployment | 987 | 10 | 0 | 3 |
| Total | 2,057 | 126 | 0 | 17 |

In 58 additional triplets, GRPO succeeded on both recovery and refusal.
That accounts for 116 of 126 gains. On every newly successful task GRPO
obtained an extra receipt that Full lacked. Here a receipt means a successful
count, a primary-source timestamp or a backup page at any turn. This is
an observed association. The comparison cannot isolate the effect of
changing one call or of pairing the training environments.

### Deployment reward accounting

For each row, sum the paired terminal reward differences and divide by
**all 1,000 deployment tasks**. Successful answers earn 1 and justified
refusals earn 0.7 before a deduction of `0.5 × spent / budget`. Failure
rewards depend on the [terminal outcome](../src/skepticrl/grader.py).
Budgets vary, so the calculation uses the recorded rewards directly.
Positive costs mean GRPO spent more.

| Deployment outcome | Tasks | Extra successes | Extra tool units | Contribution to utility difference |
|---|---:|---:|---:|---:|
| Clean, both succeeded | 797 | 0 | +1,022 | −0.017421 |
| Fault, both succeeded | 190 | 0 | 0 | 0 |
| Fault, GRPO only | 10 | +10 | +178 | +0.014665 |
| Fault, both failed | 3 | 0 | 0 | 0 |
| Total | 1,000 | +10 | +1,200 | −0.002755 |

Clean tasks accounted for **85.2% of the extra tool units**. Grouping the
same 1,000 tasks by stated risk shows where those costs accumulated.
Each table partitions the entire sample. Values are rounded independently.

| Stated risk | Tasks | Extra successes | Extra tool units | Contribution to utility difference |
|---|---:|---:|---:|---:|
| 1–5% | 400 | +2 | +741 | −0.008656 |
| 7.5–20% | 300 | +3 | +281 | +0.000855 |
| 30–80% | 300 | +5 | +178 | +0.005045 |

On the 400 low-risk tasks, Full checked at least once on 242 and GRPO on
366. The two additional successes in this band came with 741 additional
tool units. The low-risk reward loss outweighed the gains at higher risks.

## What changed when only the risk label changed?

We held the scan, records, tool prices and budget fixed on 797 eligible
clean deployment histories. A check requires a count, primary timestamp
or backup receipt on the **next action**. These are separate one-action
decisions. They contribute no reward to the deployment estimate.

| Policy | 1% risk | 10% risk | 80% risk | 80% minus 1% [95% CI], percentage points |
|---|---:|---:|---:|---:|
| Base | 7.9% | 6.0% | 4.3% | −3.6 [−4.9, −2.3] |
| Full 238 | 51.9% | 80.9% | 98.1% | +46.2 [+42.7, +49.6] |
| Selective 238 | 0.0% | 0.3% | 0.1% | +0.1 [+0.0, +0.4] |
| Paired GRPO step 3 | 88.0% | 97.5% | 99.9% | +11.9 [+9.7, +14.2] |
| Adaptive+ | 2.0% | 90.0% | 100.0% | +98.0 [+96.9, +98.9] |

Relative to Full, GRPO increased checking by 36.0 points at 1% risk and
1.8 points at 80%. Its greedy endpoint gap narrowed by **34.3 points**
(paired change −34.3 [−37.6, −30.7]). Most high-risk actions were already
checks under Full. These decisions measure greedy behavior and leave the
underlying probability shifts unresolved.

## Scope of the evidence

We used the same Standard AB prompt and greedy HF decoding with thinking
off for all four Qwen3-4B policies. Adaptive+ ran on the same tasks.
The [four-GPU run](final-evaluation.md#week-51a-four-gpu-execution)
partitioned tasks across devices. All four models ran on each partition.
CPU replay verified 8,800 model episodes and 9,564 model risk decisions,
re-executed Adaptive+ and restored the global order before scoring.

Intervals use 1,000 paired percentile bootstrap draws with seed 42. We
resampled within tracks, keeping triplets intact. Risk draws kept all three
levels and all policies together. Intervals measure task variation for these
fixed checkpoints. The risk panel reuses deployment histories. This is one
simulated domain, with no estimate of training-seed variability, changed
tool interfaces or performance under distribution shift.

## Reproduce the results

Run from the repository root after [local setup](../README.md#try-it-locally).
The first two commands use the base installation. The plot requires the `plot` extra. All three work on CPU
without a tokenizer, private traces, model weights or network access.

```bash
python scripts/audit_id_test.py
python scripts/audit_id_test.py --tables
python scripts/plot_id_test.py --out artifacts/figures/id_test.png
```

The [audit](../scripts/audit_id_test.py) checks the [aggregate](data/id-test-results.json)
against two separate digests for the original `report` and the descriptive
`posthoc` breakdown. It verifies the frozen plan and reconciles paired
successes, triplets, costs and both decompositions of utility. The
[figure](images/id_test.png) and [tables](id-test-tables.md) use the
original report. Public aggregate checks cannot reconstruct individual
trajectories or rerun the bootstrap.

With the original private inputs, use the [offline merge](final-evaluation.md#gpu-collection-and-recovery)
to replay all five policies and recompute the intervals. Then set
`RESULTS` to the merged directory containing `complete.json` and `report.json`.
This separate read-only export verifies the merged receipt, the four seals
and the Full and GRPO slots used for the breakdown. It excludes individual
records, run IDs, generated tokens and device metadata.

```bash
mkdir -p artifacts/final
python scripts/audit_id_test.py --archive "$RESULTS" > artifacts/final/id-test-results.json
cmp artifacts/final/id-test-results.json docs/data/id-test-results.json
```
