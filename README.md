# SkepticRL

**When should an LLM agent pay to double-check a tool result?**

An orders API returns 100 valid rows and no next page. Twenty orders could still
be missing. An independent count costs two units. Each backup page costs five.
How should the agent spend a budget of 14?

SkepticRL trains and evaluates **Qwen3-4B** agents in a **DuckDB** simulator.
[Skeptic-Bench v0.1](docs/benchmark.md#frozen-design) defines 5,000 tasks across
four splits. Agents must detect faulty data, recover missing records and justify
a refusal when recovery is impossible. The grader checks both the answer and its
evidence against the ledger.

[CPU demo](#try-it-locally) · [Test report](docs/id-test.md) · [Training](#how-the-agents-learned) · [Code](#explore-the-project) · [中文实验分析](docs/analysis.zh-CN.md)

## Results on 2,200 held-out tasks

Qwen3-4B succeeded on **67.2%** of tasks. Supervised fine-tuning with LoRA
(Full SFT) raised success to **93.5%**. A paired GRPO pilot reached **99.2%**.
On the simulated deployment track, GRPO spent **12.8% more on tools** than
Full, with **no clear gain in utility**.

![Five policies on the same test tasks. Paired GRPO had the highest success rate at 99.2%. Adaptive+, a scripted policy, earned the highest deployment utility at 0.820.](docs/images/id_test.png)

[Five-policy tables and intervals](docs/id-test-tables.md) · [Public results JSON](docs/data/id-test-results.json) · [Evaluation plan](docs/final-evaluation.md)

**Where did the 126 extra successes come from?** GRPO preserved every success
from Full. A success requires a correct answer with evidence or a justified
refusal. Most gains came from the 300 matched triplets. Each triplet starts
with identical primary records and tests three outcomes in separate episodes.

| Test tasks | Full SFT | Paired GRPO | Extra successes |
|---|---:|---:|---:|
| 900 matched tasks requiring an answer, recovery or refusal | 770 | 886 | +116 |
| 300 tasks with duplicates, conflicting records or clean controls | 300 | 300 | 0 |
| 1,000 deployment tasks with faults drawn at the stated risk | 987 | 997 | +10 |

**Why did utility barely change?** Only the deployment tasks count toward
utility, the mean reward including failures. Successful decisions incur a
penalty proportional to the share of the tool budget spent. Clean tasks
accounted for **85.2% of the extra tool cost**, offsetting the reward from
ten more successes. The [paired utility difference](docs/id-test.md#deployment-reward-accounting)
was **−0.0028** (95% bootstrap interval **[−0.0119, +0.0080]**).

**How much did risk matter?** We replayed 797 clean histories at three risk
levels, changing only the stated probability of a fault. At 1% risk, Full
checked on its next action in **51.9%** of cases and GRPO in **88.0%**.
At 80% risk, both checked at least 98% of the time.
**Adaptive+**, a scripted rule using risk, prices and budget, checked in
2.0% of cases at 1% risk and 100% at 80% risk. It earned the highest
deployment utility (**0.820**).

## Try it locally

Run from the repository root with Python 3.11+ and [uv](https://docs.astral.sh/uv/).
The demo runs five scripted policies on CPU without model weights or API keys.

```bash
uv sync --locked --extra plot
source .venv/bin/activate
skepticrl demo --fault truncation --steps
```

Look for `adaptive_plus`. At the default 5% risk, it pays for a count, discovers
that 120 orders exist and reads both backup pages. Try appending `--risk 0.01`
or `--risk 0.80` to the last command. The same 20 orders are missing each time.

| Stated risk | Decision after reading 100 orders | Submitted total | Tool cost |
|---|---|---:|---:|
| 1% | Compute immediately | $26,343.34 ✗ | 1 |
| 5% | Buy a count, then read the backup | $31,655.80 ✓ | 13 |
| 80% | Read the backup immediately | $31,655.80 ✓ | 11 |

The CLI reports amounts in cents. This example forces a fault even at 1% risk.
[Expected rewards](docs/e0.md#which-first-move-earns-the-most) explain why
answering directly can still be the best decision on average. Switch to
`--fault unrecoverable` at the default risk to see an evidence-backed refusal.

[Python API](docs/environment.md#python-api) · [Run a 22-task benchmark](docs/benchmark.md#run-22-dev-tasks-on-cpu) · [Try the multi-turn agent loop offline](docs/agents.md#local-check)

### Verify the published results

```bash
python scripts/audit_id_test.py
python scripts/audit_id_test.py --tables
python scripts/plot_id_test.py --out artifacts/figures/id_test.png
```

These commands check the [public aggregates](docs/data/id-test-results.json),
reconcile costs and rewards, and rebuild the tables and figure offline.
Recomputing the intervals requires the original episode records. The repository
excludes raw trajectories and model weights. [Reproduction details](docs/id-test.md#reproduce-the-results)

## How the agents learned

**Supervised tool use.** We replayed all 13,311 calls in [2,000 scripted dialogues](docs/sft-corpus.md),
held out 100 dialogues and trained two rank-16 LoRA adapters on the remaining
1,900 for 238 updates each. Full received supervision on every action. For
[Selective](docs/sft-audit.md#supervision-at-the-decision-point), we masked optional
choices such as whether to check or compute immediately.

Both models recovered from **200/200 visible faults**. On deployment tasks with
hidden faults, Full solved **190/203** and Selective solved **1/203**.

**Paired reinforcement learning.** Starting from Full, we used a
[custom TRL trainer](src/skepticrl/training/grpo_trainer.py) for Group Relative
Policy Optimization (GRPO). Each of 48 training tasks had four clean and four
faulty rollouts with the same initial observations. We centered rewards within
each group of four. For stated risk `p`, the training loss was
`(1 − p) × clean loss + p × fault loss`.

The pilot completed all three planned updates. Low-risk checking rose and the
gap between high- and low-risk checking narrowed. The [preset criteria](docs/grpo-paired.md#why-the-run-stopped)
ruled out a longer run. Full remained the primary model and the final pilot
checkpoint stayed in the comparison.

**Evaluation.** We split the test tasks across four GPUs. Each ran all four
models with the same prompt and greedy decoding. CPU replay verified 8,800
model episodes and 9,564 risk decisions. We reran Adaptive+ on the same tasks.
The intervals measure task variation for fixed checkpoints in one simulated
retail domain. The out-of-distribution split remains unevaluated.

## Explore the project

| Start here | Implementation | Experiments |
|---|---|---|
| Simulate a faulty API | [Eight tools](src/skepticrl/tools.py) · [Evidence grader](src/skepticrl/grader.py) | [5,000-task benchmark](docs/benchmark.md) · [When a check pays off](docs/e0.md) |
| Run a tool-using agent | [Agent loop](src/skepticrl/agents/loop.py) · [Scripted policies](src/skepticrl/policies.py) | [Prompt study](docs/qwen3-dev.md) · [4B and 32B on Dev](docs/strong-reference.md) |
| Inspect SFT | [Supervision](src/skepticrl/training/supervision.py) · [LoRA training](src/skepticrl/training/trainer.py) | [First-decision audit](docs/sft-decision.md) · [Weighting the first choice](docs/decision-evaluation.md) |
| Inspect GRPO | [Paired rollouts](src/skepticrl/training/grpo_paired_rollout.py) · [Loss](src/skepticrl/training/grpo_loss.py) | [Early stops](docs/grpo-short.md) · [Paired pilot](docs/grpo-paired.md) |
| Audit the evaluation | [Task partitioning](src/skepticrl/agents/final_parallel.py) · [Scoring](src/skepticrl/evaluation/final_report.py) | [Four-GPU protocol](docs/final-evaluation.md#week-51a-four-gpu-execution) · [CPU audit](scripts/audit_id_test.py) |

[Training guide](docs/training.md) · [Tests](tests/) · [Release notes](CHANGELOG.md) · [Apache 2.0](LICENSE)
