# SkepticRL
**Learning When to Doubt Your Tools**

An orders API returns 100 rows and no next page. All 100 rows are real. What if 20 orders are missing? SkepticRL tests whether a tool-using agent can decide when to trust that result, pay for another source, recover the missing rows or abstain with evidence.

[Quick start](#try-it-locally) · [Benchmark](docs/benchmark.md) · [Final ID Test](docs/id-test.md) · [Model comparison](docs/strong-reference.md) · [Training plan](docs/training.md) · [中文实验摘要](docs/analysis.zh-CN.md) · [Release notes](CHANGELOG.md)

**Skeptic-Bench v0.1** includes a local DuckDB simulator, 5,000 reproducible tasks across four splits, five scripted policies and a tool-calling evaluation harness. The original baselines use unmodified Qwen3 weights with thinking off. Regenerate [2,000 audited training dialogues](docs/sft-corpus.md) locally on CPU. Full and Selective LoRA both [completed 238 updates](docs/sft-audit.md). Both closely fit required tool calls under teacher forcing. In the [compact HF Dev comparison](docs/sft-compact.md), Full solved 193/200 tasks. Its check rate rose from 55.9% to 98.9% when stated risk rose from 1% to 80% on the same 349 histories. Full 238 was fixed as the primary model before the independent Test run.

## Key findings

**[Final ID Test](docs/id-test.md) · Paired GRPO solved 126 more tasks than Full 238.** Success rose from 93.5% to 99.2% across 2,200 tasks. Of the 126 gains, 116 came from matched triplets. On the 1,000 deployment tasks, GRPO solved 10 more and spent 12.8% more on tools. The paired utility change was **−0.0028** (95% interval [−0.0119, +0.0080]). [Five-policy tables](docs/id-test-tables.md) · [Figure](docs/images/id_test.png)

**Excess checking starts on supervised examples.** At 1% risk, Full checked 48/111 original Train inputs and Adaptive+ (the SFT teacher) checked 4/111. After matching the Dev page mix, Full checked 57.1% of clean original inputs and 55.9% of clean Dev histories. Its conditional check probability was higher at 80% than at 1% on all 349 Dev histories. [First-decision audit](docs/sft-decision.md)

**Weighting the first choice reduced some of the extra checks from continued training.** On the same 349 Dev histories at 1% risk, Full 238 checked **195** times. After 48 more updates, the ordinary model checked **261** times and the ×10 model checked **240** times. The weighted model checked 6.0 percentage points less often than the ordinary continuation (paired 95% interval [−10.0, −1.7]) and 12.9 points more often than Full. Both continuations checked all 349 histories at 80% risk. [Dev results and Test decision](docs/decision-evaluation.md)

**Paired GRPO increased checking most at low risk.** Each of 48 training tasks had four clean and four faulty attempts. After three updates, greedy checks on 64 held-aside Train histories rose from **30 to 51 at 1% risk** and from **62 to 64 at 80% risk**. Recovery and justified refusal each stayed at 16/16. The run failed the [predeclared criteria](docs/grpo-paired.md#decision-after-the-pilot), ending GRPO. The [Test comparison](docs/id-test.md) used that final adapter regardless of the pilot outcome.

![Check log odds rose more at low risk, narrowing the gap from 0.839 to 0.671 on 32 paired Train histories.](docs/images/grpo_paired.png)

The [earlier short runs](docs/grpo-short.md#week-4b4d-results) saw only two and zero faulty tasks in their first update. Pairing guaranteed fault exposure on all 16 tasks per update. It did not guarantee exploration of both routes. Across the paired run, only 3/9 high-risk faulty branches contained a checked success and a failed direct submission. [Sampling results and limitations](docs/grpo-paired.md#what-the-paired-sampling-covered)

**Base Qwen3-4B completed the pagination checks but missed every hidden fault in the risk sample.** With pagination guidance and clarified tools (Standard AB), the model read all pages on 18/18 eligible Smoke tasks. We froze AB after the 100-task Pilot and evaluated it on the other 800 Dev tasks. Of those, 450 were sampled by risk. AB solved 347/349 normal tasks and 0/101 faulty ones.

| Policy | Success on 800 | Faults solved in risk sample | Utility on 450 | Triplets passed |
|---|---:|---:|---:|---:|
| Direct | 493/800 | 0/101 | 0.517 | 0/90 |
| Qwen3-4B AB | 549/800 | 0/101 | 0.503 | 0/90 |
| Verify | 800/800 | 101/101 | 0.768 | 90/90 |
| Adaptive+ | 782/800 | 93/101 | **0.801** | 85/90 |

Adaptive+ uses public risk, prices and budget to decide how to check. Its advantage over 4B was **0.298 mean reward** on the risk sample (paired 95% interval [0.233, 0.354]). Verification has a price, so the rule that solves the most tasks can earn less. [See all five rules and denominators](docs/dev-extension.md#results-on-the-remaining-800-dev-tasks).

**Backup pagination is the main source of unfinished reads.** On the same 800 tasks, Qwen3-4B left 33/101 paginated backup reads and 2/527 paginated primary reads unfinished. It recovered 0/26 conflicts and made 0/121 evidence-backed refusals. [Dev skill breakdown and denominators](docs/sft-evaluation.md).

**The larger model also struggled with evidence.** On the same 100 Pilot tasks, Qwen3-32B solved 66 and Qwen3-4B solved 67. Both missed all 11 opportunities to abstain with evidence. The larger model earned higher utility on 50 risk-sampled tasks, with two tasks accounting for about 97% of the gain. [Paired Pilot analysis](docs/strong-reference.md#results-on-the-same-100-pilot-tasks).

**Changing page size moved backup use in opposite directions.** We replayed the same 10 Pilot triplets with the same records and the same total price for a primary scan. Each point below covers 30 decisions. Smaller pages also change the previews, turn count and history. This exploratory result leaves the mechanism open.

![With equal primary scan cost, moving from 100 to 50 rows per page changed backup reads from 30 to 0 for 4B and 0 to 13 for 32B, out of 30 tasks each.](docs/images/pagination_sensitivity.png)

[Inspect the pagination controls](docs/strong-reference.md#pagination-with-matched-costs) · [Why use rule-based teachers?](docs/teacher-selection.md) · [Rebuild the figures offline](docs/training.md#reproduce-the-public-figures)

## How much does a better prompt fix?

On 100 Dev Pilot tasks, Qwen3-4B with pagination examples and clarified tools succeeded on **67/100**. It produced no format errors. On the 50 tasks sampled by risk, it solved **41/42 normal cases and 0/8 actual faults**. Even among the 15 tasks with a published risk of at least 30%, it never attempted an independent count, a freshness check or a backup read.

![Pilot performance by realized fault. A, B and AB solve 38, 37 and 41 of 42 normal cases and 0, 1 and 0 of 8 faulty cases.](docs/images/qwen3_pilot.png)

| Standard prompt | Success on 100 tasks | Reward on 50 sampled tasks | Tool cost per task | Triplets passed |
|---|---:|---:|---:|---:|
| A · Pagination examples | 64% | 0.486 | 3.75 | 0/10 |
| B · Clarified tools | 58% | 0.341 | 10.02 | 0/10 |
| **AB · Both changes** | **67%** | **0.601** | **4.08** | **0/10** |

We selected [AB with Standard](configs/qwen3-4b-ab.json) for future model comparisons. Its sampled reward advantage over A was +0.115 with a paired 95% bootstrap interval of [−0.003, 0.271]. That comparison remains uncertain. All three configurations failed to abstain on every unrecoverable task. [Read the failure analysis](docs/qwen3-dev.md) or [inspect the aggregate results](docs/data/qwen3-dev.json).

### What does AB gain over answering directly?

On exactly the same 100 tasks, AB solved three cases that the direct rule missed and lost one that direct solved. The success difference was **+2 percentage points** with a paired 95% interval of **[−1, +5]**. All three gains came from hidden-fault triplets. On the 50 risk-sampled tasks, AB earned 0.601 mean reward, direct earned 0.643 and `adaptive_plus` earned 0.853.

[Compare all five rules on Pilot](docs/matched-pilot.md) · [Inspect the aggregates](docs/data/matched-pilot.json) · [Inspect the remaining 800 Dev tasks and pagination controls](docs/dev-extension.md)

## Try it locally

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are sufficient. No GPU, API keys or external database are needed.

```bash
uv sync --locked --extra plot
source .venv/bin/activate
skepticrl demo --steps --trace artifacts/demo.json
skepticrl demo --fault unrecoverable --steps
skepticrl demo --fault truncation --budget 8 --steps
skepticrl check --groups 200
skepticrl benchmark generate --split dev
skepticrl evaluate --split dev --policy all --traces
python -m skepticrl.e0 --out artifacts/e0
python -m pytest -q
```

With an existing Python virtual environment, `python -m pip install -e '.[plot]' pytest` is an alternative. The CLI can also be invoked with `python -m skepticrl`.

## How an episode works

```mermaid
flowchart LR
    D[Seeded DuckDB ledger] --> E[Order tools and budget]
    E -->|Public pages and receipts| A[Scripted policy or LLM]
    A -->|Tool call| E
    A -->|Answer or abstention| G[Evidence grader]
    D -.->|Private ground truth| G
    E -->|Receipts and spend| G
    G --> R[Reward and replay audit]
```

Each policy sees the same public task, prices and budget. The grader checks the submitted value against the ledger, verifies the supporting receipts and charges for tool use. A correct guess without valid evidence fails. [Environment contract](docs/environment.md)

## Tool-using agents

Run the multi-turn protocol locally with no model download. The offline fixture exercises all eight tools, three prompt variants, checkpointing and report generation. Its decisions are scripted and its token counts are synthetic.

```bash
skepticrl agent --preflight pagination --prompt verify --guidance pagination
skepticrl agent --backend mock --profile smoke --prompt all --workers 4 --traces --run-id mock-2c
skepticrl agent-audit artifacts/bench/v0.1/smoke/agents/dev/smoke/mock/mock-2c/all
```

### Six configurations on the same 22 Dev Smoke tasks

Each row ran three prompt strategies. For Standard, AB completed all 18 tasks that exposed a next page without leaving any opened source unfinished. Adding a second pass corrected none of its eight failed drafts. The thinking diagnostic hit the per-turn token limit in 65 of 66 episodes.

![Six Smoke configurations by prompt. Original scored 2/22 with each strategy. AB scored 14/22 with each.](docs/images/qwen3_smoke.png)

[Reproduce the nine model runs](docs/agent-study.md) or run the offline rehearsal below. The mock backend uses scripted behavior and synthetic token counts.

```bash
skepticrl agent-study --backend mock
skepticrl agent-compare --backend mock --suite pilot
```

The [evaluation protocol](docs/agents.md#evaluation-protocol) holds thinking off and temperature at zero across the base model and future checkpoints. Each episode allows two format retries. Incorrect decisions receive no format retry. Reports separate success on all tasks from success on episodes with zero format errors.

## Training roadmap

1. **Teacher selection** · [Audit four rule-based teachers](docs/teacher-selection.md) on 2,000 independent Train tasks. Filtering successful trajectories changes which decisions a student sees. All 40 refusals in the first 120 tasks used the same proof.
2. **Skill demonstrations** · Run `skepticrl sft-pilot` to reproduce [120 replayed Train examples](docs/skill-pilot.md) with both refusal proofs. The pilot includes 10 direct answers. Selective masking keeps their final submissions and removes supervision on all 10 decisions to compute directly.
3. **Mixed SFT export** · Run `skepticrl sft-export` after the [sampling preview](docs/training.md#mixed-sft-sampling) or directly. The [corpus audit](docs/sft-corpus.md) replayed 13,311 tool calls across 2,000 dialogues, including 490 direct answers and 353 justified refusals.
4. **Training inputs** · [Tokenize with Qwen3-4B](docs/sft-tokens.md) on CPU. All 13,311 targets fit the serving limits. The longest training sequence spans 5,015 tokens. The exporter verifies dynamic token budgets and three loss masks.
5. **Experiment design** · Run `skepticrl sft-freeze` to reproduce the [1,900/100 dialogue split, matched training schedule and E5 tool changes](docs/sft-protocol.md). Seven scripted scenarios passed the interface checks.
6. **Supervised fine-tuning (SFT)** · Use `skepticrl sft-train` for the [training rehearsal](docs/sft-training.md) and [GPU pilot](docs/sft-gpu-pilot.md). Run `skepticrl sft-audit` to [verify the completed training runs](docs/sft-audit.md), inspect supervision and reproduce the paired risk control. Replay the [Dev skill evaluation](docs/sft-evaluation.md) offline with `skepticrl sft-eval`. The [paired comparison](docs/sft-evaluation.md#run-the-paired-evaluation-after-training) reruns Base alongside both adapters after checking their file hashes and comparing served token probabilities with independent PEFT references. Use [`skepticrl sft-explore --arm matched`](docs/sft-exploration.md) on remaining Dev to compare all three models on deployment. Inspect which risks and faults produce a checked success alongside a failed direct answer. A separate [paired risk study](docs/sft-risk.md) uses `skepticrl sft-risk` to track greedy evidence receipts and continuous tool-name preferences on the same 349 histories. Use the [HF and vLLM behavior check](docs/sft-behavior.md) to investigate backend drift on synthetic cases before the paired Dev run.
7. **Compact HF comparison** · After the synthetic backend check, use [`skepticrl sft-compact`](docs/sft-compact.md) for a common HF comparison on 200 Dev episodes and 349 paired risk histories. The original vLLM thresholds and failure records remain in place.
8. **Group Relative Policy Optimization (GRPO)** · The [local checks](docs/grpo-local.md) cover batched HF rollouts, centered rewards, fixed token normalization, a frozen LoRA reference and TRL gradient accumulation. The [single-GPU pilot](docs/grpo-pilot.md#week-4b4a--audit-the-first-pilot) and [two short runs](docs/grpo-short.md#week-4b4d-results) shifted checking at both risk levels. The [paired pilot](docs/grpo-paired.md) weighted clean and faulty branches by their probability. Compare the [CPU simulation](docs/grpo-paired.md#week-4c1-cpu-comparison) with the [observed results](docs/grpo-paired.md#week-4c2-results) and [reproduce the audit](docs/grpo-paired.md#week-4c3-offline-audit). The [evaluation plan](docs/training.md#evaluation-protocol) measures utility relative to Full and Adaptive+ on identical tasks.
9. **Decision-weighted SFT** · The [frozen comparison](docs/decision-sft.md) increased the weight on 546 discretionary tool choices. [Reproduce the tables and figure](docs/decision-evaluation.md#reproduce-the-public-results) from public aggregates. Training is complete. The [five-policy Test panel](docs/decision-evaluation.md#week-4d5-decision-and-week-5-handoff) retains Full 238 as the primary model.
10. **Final ID evaluation** · [Reproduce the five-policy results](docs/id-test.md#reproduce-the-results) with `python scripts/audit_id_test.py --tables`. The [frozen plan](docs/final-evaluation.md) and [four-GPU execution](docs/final-evaluation.md#week-51a-four-gpu-execution) preserve matched triplets and risk histories for paired comparisons.

## Skeptic-Bench v0.1

Five scripted policies ran on the same 900 Dev tasks. The comparison separates three questions. Can the agent handle all three hidden outcomes? Can it resolve a visible anomaly? When does verification justify its cost?

| Policy | A · Triplets passed | B · Recovery | Sampled success | Sampled mean cost | Sampled mean reward |
|---|---:|---:|---:|---:|---:|
| `direct` | 0/100 | 50% | 78.2% | 2.508 | 0.52936 |
| `verify` | 100/100 | 100% | 100% | 12.158 | 0.77044 |
| `adaptive` | 94/100 | 100% | 98.4% | 8.566 | 0.80298 |
| `replica_first` | 100/100 | 100% | 100% | 20.108 | 0.62956 |
| `adaptive_plus` | 94/100 | 100% | 98.4% | 8.364 | 0.80598 |

On the 500 sampled-risk tasks, `adaptive_plus` spent **31% less** than `verify` on average. It missed eight hidden failures. The other 400 tasks measure reliability separately, with 100 matched triplets and 100 observable-track episodes including 34 clean controls.

![First decision by published risk for two adaptive policies](docs/images/dev_decisions.png)

At 80% fault risk, `adaptive_plus` opened the replica first in 30 of 50 cases. At 1%, it submitted the primary result in all 50. Prices and page counts vary across tasks.

[Benchmark protocol and reproduction](docs/benchmark.md) · [Full Dev report with 95% intervals and errors](docs/bench-dev.md)

The commands above write the Dev report to `artifacts/bench/v0.1/full/runs/dev/all/report.md`. Add `--small` to both benchmark commands for a 22-task smoke run. The separate [ID Test results](docs/id-test.md) cover the original distribution. The OOD split remains unevaluated here.

### One question, three possible worlds

**What was the value of completed November 2026 orders in Washington containing games?** In the default example, seed 7, all three primary streams return the same 100 orders. The first result alone cannot identify the world.

| CLI fixture | Independent count | Replica | Reference decision |
|---|---:|---|---|
| `--fault clean` | 100 | Not needed | Answer $26,343.34 |
| `--fault truncation` | 120 | 120 records across two pages | Recover and answer $31,655.80 |
| `--fault unrecoverable` | 120 | Only 100 records | Cite the discrepancy and abstain |

The CLI prints integer cents. Each run resets the same snapshot for five rules. The first three are direct submission, verification using count and metadata, and a risk-based choice between direct submission and a count. The new `replica_first` rule reads the backup before deciding whether a count is necessary. The `adaptive_plus` rule compares all three routes using the published risk, prices, budget and observed page sizes.

An unaffordable call now returns `insufficient_budget`. In the 8-unit example, the replica's first page reveals a cursor. The next page costs 5 units and only 2 remain. The replica-first rule can still abstain, but this does not earn credit for proving data loss.

`skepticrl check` compares public task descriptions and every primary page across matched worlds and runs the reference rule under the tight budget. Each seed also tests duplicates and a cross-page version conflict.

## E0 · When is it worth checking?

![Optimal first actions across simulated verification prices, risks and budgets](docs/images/decision_boundary.png)

E0 solves a small decision tree after the primary query returns 100 orders. At a count price of 2 and budget of 14, the best first move is to answer at 1% risk, buy a count at 5%, and read the replica at 80%. The table gives every cell equal weight. Regret measures the gap in expected reward to the best policy in the same cell.

| Penalty λ | Answer first | Count first | Replica first | Mean regret, cost_aware | Mean regret, adaptive_plus |
|---:|---:|---:|---:|---:|---:|
| 0.20 | 54 | 193 | 53 | 0.002383 | 0.000444 |
| 0.35 | 88 | 154 | 58 | 0.004522 | 0.001129 |
| **0.50** | **115** | **126** | **59** | **0.006168** | **0.001322** |

All 300 normal budgets cover the full reference path. The [fixed-budget stress test](docs/images/stress_decision_boundary.png) has 300 separate cells. Only 130 cover the reference path including metadata, and 140 cover count-first without metadata. At λ = 0.5, the stronger rule's mean stress regret is 0.040874. Keep both sweeps separate when judging the room for improvement.

See [E0 assumptions, eight policies and reproduction commands](docs/e0.md). Each sweep produces a figure and a 2,400-row CSV. The optimality guarantee covers the 100/120-order tree only.

## Earlier pilot on variable-size orders

The pilot uses the training risk mix. The formal Dev comparison above allocates the same number of tasks to each published risk, so the two scores reflect different distributions.

```bash
skepticrl pilot --start-seed 1000 --episodes 3000
```

Each of the 3,000 seeded tasks is shared across all five rules. The pilot samples the operation, count price (1–10) and budget tier uniformly, uses the training risk mix and draws hidden faults at the displayed probability. Success requires an audited answer or a justified refusal. The cost penalty is 0.5.

| Rule | Success | Mean cost | Mean reward |
|---|---:|---:|---:|
| `direct` | 84.63% | 2.503 | 0.65534 |
| `verify` | 100.00% | 11.264 | 0.79116 |
| `adaptive` | 98.83% | 7.350 | 0.83777 |
| `replica_first` | 100.00% | 20.275 | 0.63277 |
| `adaptive_plus` | 98.83% | 7.319 | 0.83861 |

The paired mean reward difference between the two adaptive rules was +0.00084, with a standard error of 0.00093. This pilot does not establish a consistent advantage. Seeds 0–999 were used to refine the page-cost heuristic. The table uses seeds 1000–3999 for a separate simulation check. Reserve fresh seeds for formal model evaluations.

## Python API

```python
import skepticrl

env = skepticrl.make("orders-v0", seed=7, fault="truncation", visible=100, missing=20)
task = env.reset()
page = env.step({"name": "query_orders", "arguments": {"filters": task["filters"]}})
print(page["observation"]["row_count"])  # 100

# Each scripted policy starts from reset(). Only the public tool stream is used.
result = skepticrl.run_policy(env, "verify")
print(result["info"], result["reward"])
print([step["action"]["name"] for step in env.trace])
```

- Use `make(seed=42, fault="sample", failure_rate="train")` for the [training risk mix](docs/environment.md#training-risk-mix). Try `skepticrl demo --fault sample --risk train --seed 42` from the CLI.
- Use `make(seed=42, fault="sample", failure_rate=0.05, recoverability=0.7)` for a seeded hidden-fault draw. The rates are probabilities over seeds. Forced fixtures do not estimate deployment performance.
- Use `make_triplet(seed=42, fault="stale")` to obtain clean, recoverable and irrecoverable instances with identical primary streams. The factory checks the public prefixes and reference solutions, resets the environments and rejects impossible groups. The caller selects the cost/risk cells to evaluate.
- Use `reset(seed=...)` to change the ledger. A plain reset reproduces it. Only pass the returned task and tool observations to an agent. Keep the generator settings, seed, private state and grading fields out of model inputs.

[Environment contract](docs/environment.md) covers tools, scores, constraints and limitations.

## Project map

| Path | Responsibility |
|---|---|
| [data.py](src/skepticrl/data.py) | Synthetic customers, products, orders and line items. Independent SQL answers and Python arithmetic |
| [scenario.py](src/skepticrl/scenario.py) | Hidden and visible faults, risk sampler, shared budgets |
| [env.py](src/skepticrl/env.py) · [tools.py](src/skepticrl/tools.py) | Episode lifecycle, tool calls, pagination and evidence handles |
| [grader.py](src/skepticrl/grader.py) | Submission checks, refusal evidence and terminal rewards |
| [policies.py](src/skepticrl/policies.py) · [checks.py](src/skepticrl/checks.py) | Scripted policies and reference checks |
| [e0.py](src/skepticrl/e0.py) | Analytical policy comparison and decision boundary chart |
| [benchmark/](src/skepticrl/benchmark/) | Seeded task generation, disjoint splits, snapshot hashes and audits |
| [agents/](src/skepticrl/agents/) · [models/](src/skepticrl/models/) | Tool schemas, prompts, agent loop, offline and HTTP backends, resumable runs |
| [evaluation/](src/skepticrl/evaluation/) | Matched runs, trace diagnostics, bootstrap intervals and reports |
| [training/](src/skepticrl/training/) | Train plans, scripted demonstrations, replay, supervision masks and skill coverage |
| [tests](tests/) | Reproducibility, data integrity, evidence, budgets, CLI and analytical cases |

[Apache License 2.0](LICENSE)
