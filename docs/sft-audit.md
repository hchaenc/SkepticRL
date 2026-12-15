# Week 3D.2.6 · What the two SFT runs establish

**Both adapters fit the required calls closely.** Training records show a large difference in imitation of optional decisions. Whether either model buys evidence when it is valuable still requires behavioral evaluation. We froze the risk intervention and fallback rule after inspecting the two training runs and independent reference scores, before collecting the adapter Dev outcomes.

[Aggregate data](data/sft-audit.json) · [Training protocol](sft-protocol.md) · [Chinese analysis](analysis.zh-CN.md)

| Question | Evidence to collect | Interpretation |
|---|---|---|
| Can the policy carry out the required skills? | [3D.1](sft-evaluation.md) · greedy, 800 remaining Dev tasks per model | Check clean success, eligible pagination errors, conflict recovery, valid and false refusals. Inspect replica exposure with unfinished reads. |
| Can a sampler reach useful alternatives? | [3D.2](sft-exploration.md) · eight runs per task at temperature 0.7 and top-p 1 | On the 450 deployment tasks, separate route coverage, successful rescues and variation due only to cost. |
| Does the announced risk change a decision? | [Paired intervention](#paired-risk-intervention) · one greedy next action per task and risk | Hold the history fixed. A positive endpoint contrast measures a response to the stated prior. It says little about the optimal level of checking. |

Only the original risk-sampled deployment track contributes to utility and the gap to Adaptive+. The intervention, validation set and reference probes are separate diagnostics.

## Training and validation

One paired Qwen3-4B LoRA experiment on two A40s used the same initial adapter, 1,900 training dialogues, two epochs and 119 updates per epoch. Both arms used one call per forward pass. The primary comparison stays at step 238. The separate required-loss rule also chose 238 over 119 for each arm.

| Across both epochs | Full | Selective |
|---|---:|---:|
| Training calls | 25,354 | 22,602 |
| Forward tokens | 73,268,728 | 65,516,154 |
| Supervised tokens | 1,331,660 | 1,178,740 |
| Training hours excluding validation | 13.26 | 11.82 |
| Clipped updates | 4 | 3 |

We evaluated the same 100 held-out dialogues at both checkpoints. All losses below are natural-log negative log likelihood (NLL) per target token under the correct history, including the end token.

| Validation at step 238 | Calls | Tokens | Full | Selective |
|---|---:|---:|---:|---:|
| Required | 564 | 28,972 | 0.00015141 | 0.00001609 |
| Optional | 70 | 3,615 | 0.014401 | 0.117677 |
| All | 634 | 32,587 | 0.001732 | 0.013069 |

The geometric mean probability of a required target token, `exp(−NLL)`, is 0.999849 and 0.999984 respectively. A top-1 error implies a target probability at most 0.5 and costs at least `ln(2)`. The required NLL sums of 4.38664 and 0.46626 therefore allow **at most 6 and 0** such errors. Each affected call consumes at least one error. At least **558/564 Full and 564/564 Selective** calls have all target tokens ranked first on the provided prefixes. These are bounds from aggregate losses. The stored logs lack per-token argmax predictions, and Full could also match all 564 calls.

The Selective second-epoch training loss is 0.00001546 after weighting by labels. Rounding can hide it. Optional targets account for 99.89% of its final validation NLL and include tool arguments and formatting. Selective leaves those targets out of optimization. Neither a relative reduction near zero nor a higher optional NLL establishes skill retention, overfitting, or a preference for a particular tool. We have one seed and one holdout.

## Supervision at the decision point

The [audit](../src/skepticrl/training/route_audit.py) uses only the training partition, once per dialogue. It replays the supervision rule on each public history and checks the dialogue and token masks. The first decision follows the primary read, any pagination and merge.

| Lesson | Train dialogues | First decisions kept by Selective | First decisions masked by Selective |
|---|---:|---|---|
| Standard | 1,330 | 39 replica reads on conflict | 458 compute, 747 counts, 86 replica reads |
| Verify | 285 | 285 counts | 0 |
| Freshness | 285 | 260 metadata calls, 25 replica reads | 0 |

Full supervises 12,677 calls per epoch. Selective suppresses all 1,291 discretionary first choices plus 85 follow-up counts, leaving 11,301 calls. The retained labels include 1,106 `verified_compute`, 1,019 `requested_check` (545 metadata and 474 counts), 685 `recovery` (614 replica and 71 metadata), and 871 additional replica pages. **There are zero `constrained_compute` examples.** That label cannot explain a tendency toward immediate computation in this run. Other retained targets share parameters with the decision point. Their counts alone cannot identify the effect of any one group. Masking a label leaves the corresponding decision distribution free to change.

The selected Standard teachers checked on 99/500 discretionary decisions at 1–5% and 331/333 at 30–80%. At 1% and 80% specifically, the counts were 4/111 and 104/105. The often cited 18% uses a different denominator, all low-risk examples in the calibrated Standard stream (75/412). These are selected demonstrations, with possible selection effects from the success filter.

## Two unpaired tool-name probes

The archived PEFT reference fixes the history and the opening of a tool call. Add the unnormalized probabilities of the canonical `count_orders` and `query_replica` token strings. Each string probability is the exponential of the sum of its conditional token log probabilities.

| One clean, 100-row history per risk | Base | Full | Selective |
|---|---:|---:|---:|
| 1% | 92.35% | 49.66% | 21.18% |
| 80% | 81.72% | 53.51% | 22.06% |

Full assigns substantial mass to those names even at low risk. The two prefixes come from different ledgers. Other continuations, including `get_metadata`, are omitted. No argument validation, tool execution or sampling took place in these probes. A policy that varies its route independently of risk could produce this pattern. The probes cannot establish that explanation, over-checking, or actual rates of valid checks. They also cannot replace the [live adapter identity check](sft-evaluation.md#run-the-paired-evaluation-after-training).

## Paired risk intervention

[Week 3D.2.7](sft-risk.md) implements model collection and adds a secondary continuous contrast. This section defines the unchanged primary outcome and scripted control.

The [generator](../src/skepticrl/agents/risk_pairs.py) reads the frozen Dev deployment complement. Exclude 101 fault cases. All 349 clean snapshots meet the remaining conditions. The primary read must be complete, free of conflicts or duplicate IDs, and each evidence route must separately fit the call and cost budget including computation and submission. The cohort uses hidden state only for offline eligibility.

1. Exhaust the primary source, then merge multiple pages. Charge the pinned Qwen tokenizer's actual forced completion lengths, including EOS. Retain the same records, operation, prices, cursors, receipts, message ordering and budgets across all ten variants. Regenerate only the public `failure_rate` field and verify wire equality everywhere else. Never resample the ledger.
2. Evaluate Base and both step-238 adapters on the same verified serving launch. Use Standard AB, thinking off, temperature 0, seed 42, 512 tokens maximum and **no format retry**. Force no part of the next call. The design contains 3,490 separate requests per model, 10,470 across the three. These are separate from the 16,400 exploration rollouts.
3. Score one for an immediate valid independent count, primary timestamp or first replica receipt. Score zero for direct computation, other decisions, tool errors, malformed, empty or truncated output. Keep all 349 tasks in every denominator. A transport failure leaves a missing measurement and prevents analysis until resolved.
4. Report the ten rates and both switch directions. The primary contrast per model is the mean of the 349 within-task differences in receipt indicators, 80% minus 1%. The [estimator](../src/skepticrl/evaluation/risk_response.py) requires one complete grid per task. Use the same task order and 1,000 task-level bootstrap draws with seed 42 for percentile 95% intervals. Intermediate rates describe shape. A flat curve can also reflect saturation or invalid actions. Check those counts separately.

| Public risk | 1% | 2% | 3% | 5% | 7.5% | 10% | 20% | 30% | 50% | 80% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive+ checks out of 349 | 8 | 40 | 73 | 153 | 251 | 313 | 349 | 349 | 349 | 349 |

**Scripted positive control only.** Adaptive+ changes from compute to a check on 341 tasks and in the opposite direction on zero. The difference is +97.71 percentage points, with a 95% interval of [+95.99, +99.14]. This verifies that the design can detect a responsive policy. The model cells remain unmeasured. This conditional test isolates the response after a forced primary read. It cannot measure decisions before that read, recovery on faults, the net value of checking or calibration under natural risk sampling.

## Weighted fallback

The [decision rule](../src/skepticrl/evaluation/weighted.py) is frozen separately from the [GRPO pilot criteria](sft-exploration.md#frozen-pilot-criteria). Use only paired Full and Selective results from the verified remaining Dev exploration. For each model count distinct tasks with both a direct submission and an evidence receipt on separate rollouts. Count all high-risk tasks (H, out of 135), then just high-risk faults (F, out of 75). A rescue (R, out of 75) additionally requires a checked success and a failed direct submission on that task. Thus R ≤ F ≤ H.

| In priority order | Report | Action |
|---|---|---|
| Either arm has H ≥ 14 and R ≥ 8 | `retain_primary` | Keep the primary comparison. Review the other pilot criteria independently. |
| Otherwise, either arm has F ≥ 8 yet R < 8 | `review_execution` | Review skill failures, evidence validity, format errors and refusals first. |
| Otherwise, both arms lack coverage (H < 14 or F < 8 in each) | `review_weighted` | Only here consider a follow-up with weight 0.2 on optional targets after a manual skill review. |

Eight fault tasks with both routes are necessary to observe eight rescues. This conservative veto separates an opportunity shortfall from unsuccessful attempts. It cannot diagnose a causal mechanism. Missing skill or format prerequisites still block proceeding. Neither high cost-only variation nor low validation loss alone activates the fallback. Keep both original results and identify any Weighted run as an additional experiment. No code here starts training, picks a winning arm or relaxes the GRPO checks. Base, Smoke, mock and unpaired runs have no fallback decision.

## Reproduce locally

Use the repository root and the project environment with the `sft` extra. The risk section needs [pinned tokenizer files](sft-tokens.md#reproduce-on-cpu) and the frozen Dev manifest (`skepticrl benchmark generate --split dev` if absent). The routes section uses the [corpus](sft-corpus.md#reproduce-locally), [tokens](sft-tokens.md#reproduce-on-cpu) and [protocol](sft-protocol.md#reproduce-on-cpu). Fit and probes require the tokens and protocol plus the original private handoff. Fit checks steps 119 and 238, progress, summary, configuration and adapter hashes. The probes section verifies the reference against the final adapter plan. The default handoff paths are `artifacts/3d3/train` and `artifacts/3d3/reference.json`, configurable with `--checkpoints` and `--reference`.

```bash
skepticrl sft-audit --section risk --check docs/data/sft-audit.json
skepticrl sft-audit --section routes --check docs/data/sft-audit.json
skepticrl sft-audit --check docs/data/sft-audit.json
skepticrl sft-explore --backend vllm --profile remaining --arm matched --plan
```

Without `--check` the audit prints aggregate JSON. Use `--out` with a new file to save a copy. Exact checking covers the requested sections, including timing for the original runs. A new training run will have different timings. The plan prints the fallback rule and its digest before sampling. The audit generates the paired inputs and executes only the scripted control locally. It makes no model requests.
