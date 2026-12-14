# Training task design

The frozen [benchmark](benchmark.md) and the new training plans serve different purposes. The starter set contains 1,000 sampled tasks. Only 43 have unavailable data and none contain observable duplicates or version conflicts. The separate SFT plan deliberately covers all seven outcomes. The RL plan keeps the original calibrated hidden-fault sampler.

## Reproduce the local plans

Preview counts with no GPU, model downloads, API key or disk writes.

```bash
skepticrl training-plan --mode sft --episodes 120
skepticrl training-plan --mode rl --episodes 1000
```

Add `--out` to reconstruct each ledger, replay the verification policy, reject a failed or blocked reference path, and save a private `cases.jsonl` and `manifest.json` beneath the named directory. Repeating a command checks that both files still match before reuse. A different plan needs its own directory.

```bash
skepticrl training-plan --mode sft --episodes 2000 --out artifacts/training/v1/sft-0-2000
skepticrl training-plan --mode rl --episodes 1000 --out artifacts/training/v1/rl-0-1000
```

| Replayed plan | Normal | Recoverable | Unrecoverable | Total |
|---|---:|---:|---:|---:|
| Frozen Train starter | 854 | 103 | 43 | 1,000 |
| SFT candidates | 667 | 666 | 667 | 2,000 |
| RL candidates | 832 | 115 | 53 | 1,000 |

The two new plans passed 3,000 reference checks. These counts measure scenario availability. The [teacher audit](teacher-selection.md) separately checks which scripted candidates survive filtering. Demonstration export and training are pending.

### Balanced SFT cases

Every aligned block of three indices covers a normal task, a recoverable failure and an unrecoverable failure in shuffled order. They share operation, count price, budget tier and displayed risk, with independent ledgers. The recoverable cases include 167 truncations, 166 stale snapshots, 167 exact duplicates and 166 amount conflicts. The unavailable cases include 334 missing-record and 333 stale-source cases.

The plan varies ledger size across one, two and three base pages per fault type. The backup may need another page. A visible duplicate or conflict can add an extra row. Hidden faults share the same budget rule as their clean counterfactual. The displayed risk is a training feature in this balanced sample. Its observed fault frequency cannot estimate deployment performance.

### Calibrated RL cases

Each case retains `fault="sample"` and `failure_rate="train"`. The existing sampler allocates 80% probability to the 1–20% risk levels and 20% to the 30–80% levels. It draws a hidden fault at the displayed probability and uses 70% conditional recoverability. The plan keeps every outcome. Finite samples fluctuate within risk levels. Explicit observable faults are covered separately in SFT and evaluation.

### Isolation and continuation

SFT seeds start at 1,000,000 and RL seeds at 2,000,000. Each mode reserves one million indices outside the benchmark ranges. Slices are deterministic. Use `--offset 2000 --episodes 300` to extend the first SFT plan with 300 fresh tasks. Use a new output directory and avoid reusing indices within a mode.

Keep private cases, seeds, labels, ledgers, model messages and traces under ignored `artifacts/`. The driver can use `open_case` to check a saved snapshot before exposing only its public observation. Neither the teacher nor the student receives the case record.

```python
import json
from pathlib import Path
from skepticrl.benchmark.store import open_case

path = Path("artifacts/training/v1/sft-0-2000/cases.jsonl")
with path.open() as stream:
    env = open_case(json.loads(next(stream)))
public_task = env.reset()
print(public_task["question"])
```

## Week 3 skill demonstrations

The [selection audit](teacher-selection.md) found that retaining only successful paths changes the distribution of evidence collection. Use rule-based teachers for the initial skill curriculum. Keep Qwen3-32B as a [Dev reference](strong-reference.md). Any future teacher generation must use fresh Train cases.

### 3A · Inspect 120 examples before scaling

These are acceptance criteria for the proposed training data. The existing 120-task audit contains scenario and candidate counts only.

1. Start with 40 normal, 40 recoverable and 40 unavailable cases. Preserve the public prefix exactly, including budget, prices, visible conflicts, page boundaries and handles. A teacher may use only what the agent observed. Keep the grader and latent state outside the conversation.
2. Replay full calls with arguments. Record correctness, evidence validity, spend and terminal reward separately. Keep correct paths with valid evidence within twice the same-task Verify cost. Report retention before and after each filter. A rejected path cannot retroactively determine which route the student should take at an indistinguishable prefix.
3. Include inexpensive direct answers and explicitly requested checks. Verify or Adaptive+ can supply paths. Choosing count first versus replica first changes cost and available evidence. Treat that step as a decision. Vary execution only when the resulting evidence remains valid.
4. Audit the following skills among eligible tasks. Report examples, successful demonstrations and supervised turns for each, grouped by risk, page shape and price where possible. Flag empty or impossible combinations separately. Add new Train cases for coverage gaps. Do not force a zero correlation between risk and actions.

| Skill | Evidence required in the demonstration |
|---|---|
| Same-source pagination | Follow every issued cursor on its own source with the original filters. Merge all required pages. |
| Conflict recovery | Isolate a complete clean backup. Compute from that receipt without merging conflicting primary rows back in. |
| Freshness | Compare the primary timestamp with the window end. Use an up-to-date backup when available. |
| Missing records | Exhaust both sources, obtain an independent count proving a shortfall and cite the supporting receipts. |
| Stale sources | Exhaust both sources and cite both expired timestamps plus complete record evidence. |
| Direct answer | Compute on valid complete records, preserve the operation and support the final value with its receipt. |

### 3B and 3C · Prepare data and compare supervision

After inspecting the sample, target about 2,000 accepted demonstrations using fresh indices as needed. Train LoRA on Qwen3-4B for one to two epochs. Use the same non-thinking chat template, trajectory set, split, seed and training budget for a planned ablation.

- **Full action supervision.** Supervise each assistant tool call. Exclude system messages, user input and tool outputs from the loss.
- **Selective loss masking.** Keep every turn in context. Where public evidence leaves a genuine choice, mask the assistant call that commits to an optional check, a particular source or direct computation. Decide eligibility from the visible prefix, before the result. Preserve supervision on evidence handling, mandatory recovery, explicit check requests and final submissions. Log masked and supervised action counts, including direct and check initiation examples.

Masking may weaken the ability to initiate checks. Compare both variants on the skills above and on exploration. This is an experiment proposal. No training result currently favors either variant.

### 3D · Check readiness for GRPO

Evaluate skill retention on Dev. Report cursor errors per eligible episode, unfinished sources, recovery on conflicts, freshness checks, refusal recall by proof opportunity, false refusals on answerable cases, clean success and cost. Also keep the existing all-episode cursor metric for comparison. An episode can offer both kinds of refusal proof. Report actual proof usage separately from valid abstention recall.

Run a separate stochastic diagnostic with eight rollouts per Dev task. Record sampling settings. Compare distinct action sequences and arguments, reward dispersion, groups with both successful and failed rollouts, cost-only variation and the fraction of nonzero within-group advantages. If all paths follow one route or reward variation comes only from cost, inspect supervision and sampling before GRPO. Use calibrated RL cases to optimize when to buy evidence. Recheck the skills after training.

## Evaluation protocol

Use the [frozen Standard AB setup](../configs/qwen3-4b-ab.json) and [protocol](agents.md#evaluation-protocol) for formal base, SFT and GRPO evaluations. Hold pagination guidance, clarified tools, thinking off, temperature 0, seed 42, 512 tokens per turn, 4,096 generated tokens per episode, 20 calls, a repeat limit of three, two format retries and the cost coefficient of 0.5 fixed. Log each model revision and each cohort's own selection digest. The config records the original Pilot IDs through a digest. Later cohorts retain their own IDs.

| Measure | Comparison and interpretation |
|---|---|
| Primary utility U | Mean terminal reward including failures over **only** the risk-sampled tasks. Use 450 on remaining Dev for development and 1,000 on ID Test for final evaluation. Report actual fault counts. |
| Adaptive+ utility gap | U(Adaptive+) − U(model) on identical tasks. Smaller is better. Negative means the model wins. Adaptive+ is a rule, so reserve theoretical regret for [E0](e0.md). |
| GRPO increment | U(GRPO) − U(its starting SFT checkpoint) on identical tasks. Positive indicates an improvement over SFT. |
| Complete triplet success (PDSR) | Fraction of groups where all three tasks succeed. Keep normal, recovery and evidence-backed refusal results visible. |
| Refusal quality | Valid refusal recall over unavailable cases and any refusal over answerable cases. Report both numerators and denominators. |
| Risk sensitivity, planned | On matched, anomaly-free prefixes where a choice is affordable, vary only displayed risk. Compare the fraction obtaining extra evidence at 80% minus 1% and report the full curve. Hold records, page shape, prices, operation and budget fixed. |
| Pagination sensitivity | For matched billing, report backup receipt rate at 50 minus 100 rows per page, its magnitude and the 150-row control. Report normal success, recovery, PDSR and cost alongside the rate. |

Extra evidence means a successful independent count, primary freshness receipt or backup page. Report attempts and the three receipt categories separately. The existing `verification_rate` requires both count and primary freshness. A flat curve can indicate always checking or never checking. Varying the displayed risk on fixed records is a diagnostic, excluded from calibrated utility.

Compare checkpoint differences with paired 95% percentile intervals using 1,000 bootstrap draws and seed 42. Resample within track, preserve whole triplets and use the same draws across policies. Pilot helped select AB. Keep it separate from the remaining 800 Dev tasks. Never use Test or OOD for model selection. The [OOD set](benchmark.md) tests 300 triplets with changed prices and wording in the same domain.

### Limits

The current results cover simulated retail orders and two untrained checkpoints. The risk-by-pagination interaction remains untested. Page shape can change observations and context length even at matched cost. Improvements from SFT, masking or GRPO remain open questions.

## Reproduce the public figures

With the [plot extra installed](../README.md#try-it-locally), run from the repository root. No GPU or private episode archives are needed.

```bash
python scripts/plot_results.py
```

The [plotting script](../scripts/plot_results.py) reads the [remaining Dev](data/matched-remaining.json), [model comparison](data/strong-reference.json) and [teacher selection](data/teacher-selection.json) reports. Use `--out artifacts/figures` for a separate copy. The [teacher audit](teacher-selection.md#reproduction) can regenerate both Train reports from scratch. Regenerating the model aggregates requires the saved local inference archives or new model runs.
