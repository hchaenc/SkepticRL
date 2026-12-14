# SkepticRL release notes

## v0.1.0 · Skeptic-Env and Skeptic-Bench v0.1

- Simulate order analytics with silent truncation, stale snapshots, duplicate rows and conflicts. Grade both answers and refusals using receipts and tool budgets.
- Rebuild 5,000 fingerprinted tasks across Train, Dev, Test and OOD. Compare [five reference policies](docs/bench-dev.md) and inspect the [analytical decision boundary](docs/e0.md).
- Run scripted or vLLM agents with resumable checkpoints, trace replay and paired bootstrap intervals. [Qwen3-4B Dev results](docs/qwen3-dev.md) cover 396 Smoke and 300 Pilot episodes.
- Use [AB with Standard](configs/qwen3-4b-ab.json) as the evaluation baseline. It solves 67/100 Pilot tasks yet misses all eight actual faults in the 50-task risk sample.
- Generate independent, replay-checked [SFT and RL task plans](docs/training.md). This release contains scenario generation and evaluation. Teacher demonstrations, fine-tuned weights and GRPO training are planned.

### Reproduction

Use Python 3.11 or later. Follow the [quick start](README.md#try-it-locally) from the source archive. The wheel installs the simulator and CLI. The source archive also includes the locked dependencies, plots, runbooks, tests and aggregate results. Generate task ledgers locally. Model weights, credentials and raw logs stay outside the distribution.
