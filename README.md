# SkepticRL
**Learning When to Doubt Your Tools**

An orders API returns 100 rows and no next page. All 100 rows are real. What if 20 orders are missing? SkepticRL tests whether a tool-using agent can decide when to trust that result, pay for another source, recover the missing rows or abstain with evidence.

[Quick start](#try-it-locally) · [Benchmark](docs/benchmark.md) · [Qwen3-4B study](docs/qwen3-dev.md) · [Training plans](docs/training.md) · [v0.1.0 release notes](CHANGELOG.md)

**Skeptic-Bench v0.1** includes a local DuckDB simulator, 5,000 reproducible tasks across four splits, five scripted policies and a tool-calling evaluation harness. The model results below use the original Qwen3-4B weights. SFT and GRPO are planned.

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

[Compare all five rules on Pilot](docs/matched-pilot.md) · [Inspect the aggregates](docs/data/matched-pilot.json) · [Run the remaining 800 Dev tasks and pagination controls](docs/dev-extension.md)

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

## Larger-model reference

The [Qwen3-32B comparison](docs/strong-reference.md) reuses the frozen Standard AB Pilot and six pagination conditions. The 100-task Pilot and 180 repeated episodes have separate reports. Use `skepticrl reference-report --check` to verify existing 4B inputs offline, or follow the CPU rehearsal in the guide. The 32B experiment requires a separate explicit launch.

## Training roadmap

1. **Ready now** · Generate independent candidate tasks locally. Run `skepticrl training-plan --mode sft --episodes 120` to preview the mix. The [training guide](docs/training.md) covers replay, distribution checks and split isolation.
2. **SFT** · Collect teacher demonstrations, filter by correctness, evidence and cost, then fine-tune with LoRA. Check eight rollouts per task for diversity before RL.
3. **GRPO** · Sample hidden faults at the displayed risk and compare checkpoints under the frozen evaluation protocol. Reserve Test and OOD for the final comparison.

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

The commands above write the Dev report to `artifacts/bench/v0.1/full/runs/dev/all/report.md`. Add `--small` to both benchmark commands for a 22-task smoke run. The full Test and OOD comparisons are reserved for later evaluations.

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
| [training/](src/skepticrl/training/) | Independent SFT and RL task planning, private case export and reference audit |
| [tests](tests/) | Reproducibility, data integrity, evidence, budgets, CLI and analytical cases |

[Apache License 2.0](LICENSE)
