# SkepticRL
**Learning When to Doubt Your Tools**

SkepticRL studies when LLM agents should trust a tool, verify its output, recover missing data or abstain.

**Week 1.5 · Cost calibration and scripted baselines.** A tool can return HTTP 200, a plausible total, and no next page while silently dropping orders. SkepticRL exposes this failure in a reproducible DuckDB task, checks the evidence behind answers and abstentions, and measures the cost of looking twice. SFT and GRPO on Qwen3-4B are planned. All results below use scripted policies or an analytical model.

## Try it locally

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are sufficient. No GPU, API keys or external database are needed.

```bash
uv sync --locked --extra plot
source .venv/bin/activate
skepticrl demo --steps --trace artifacts/demo.json
skepticrl demo --fault unrecoverable --steps
skepticrl demo --fault truncation --budget 8 --steps
skepticrl check --groups 200
python -m skepticrl.e0 --out artifacts/e0
python -m pytest -q
```

With an existing Python virtual environment, `python -m pip install -e '.[plot]' pytest` is an alternative. The CLI can also be invoked with `python -m skepticrl`.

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

## Scripted pilot on variable-size orders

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
| [tests](tests/) | Reproducibility, data integrity, evidence, budgets, CLI and analytical cases |

[Apache License 2.0](LICENSE)
