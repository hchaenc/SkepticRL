# SkepticRL
Learning When to Doubt Your Tools: cost-aware verification, recovery, and abstention for LLM agents via RL (SFT + GRPO on Qwen3-4B).

**Week 1 · Runnable simulation.** A tool can return HTTP 200, a plausible total, and no next page while silently dropping orders. SkepticRL exposes this failure in a reproducible DuckDB task, checks the evidence behind answers and abstentions, and measures the cost of looking twice. Training Qwen3-4B is planned. All results below use scripted policies or an analytical model.

## Try it locally

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are sufficient. No GPU, API keys or external database are needed.

```bash
uv sync --locked --extra plot
source .venv/bin/activate
skepticrl demo --steps --trace artifacts/demo.json
skepticrl demo --fault unrecoverable --steps
skepticrl check --groups 100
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

The CLI prints integer cents. Each demo runs three rules on the same snapshot. **Direct** reads the primary stream and deduplicates it. **Verify** always checks count and freshness and consults the replica if needed. **Adaptive** estimates whether the gain from a count check justifies its cost. It assumes one additional replica page on recovery, so its estimate is approximate for other page layouts.

`skepticrl check` compares public task descriptions and every primary page across matched worlds and runs the reference rule under the tight budget. Each seed also tests duplicates and a cross-page version conflict. This is a generator and grader smoke test, not a measure of trained model performance.

## E0 · When is it worth checking?

![Optimal first actions across simulated verification prices, risks and budgets](docs/images/decision_boundary.png)

The chart shows an exact solution for a **simplified** decision tree after an initial 100-row query. At budget 15 and count cost 2, the best first move switches from answering at 1% fault risk to checking the count at 5%. At higher count prices, reading the replica first can be preferable. The lowest budget deliberately tests infeasible recovery paths.

See [the E0 assumptions and six policies](docs/e0.md). Reproduce the figure and a CSV with expected utility, tool cost, success and regret for 300 settings and six policies using the command above. The tree omits metadata and other faults, so its optimum applies only to E0.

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
