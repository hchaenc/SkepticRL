# Skeptic-Bench v0.1

A simulator can know the entire ledger even when an agent sees only a plausible subset. Skeptic-Bench uses that distinction to score both the decision and the supporting evidence. The v0.1 results cover [five rules on full Dev](bench-dev.md) and [Qwen3-4B on Smoke and Pilot](qwen3-dev.md). Subsequent experiments cover [the remaining 800 Dev tasks](dev-extension.md) and [Qwen3-32B on the same Pilot and pagination controls](strong-reference.md). The [final ID Test](id-test.md) compares four model policies with Adaptive+ on the same 2,200 tasks. Compare policies only on matching cohorts. See the [tool contract](environment.md) and the [separate training plans](training.md).

## Reproduce the comparison

Run from the repository root with Python 3.11+.

```bash
uv sync --locked --extra plot
source .venv/bin/activate
skepticrl benchmark generate --split dev
skepticrl benchmark validate --split dev
skepticrl evaluate --split dev --policy all --traces
skepticrl report --split dev --policy all --resamples 1000 --bootstrap-seed 42
python scripts/plot_dev.py
```

The plot uses the full Dev run and the optional plotting extra. Evaluation writes the report automatically. The separate report command reads the checked episode file and recomputes statistics without taking any new actions. To run one rule, replace `all` with `direct`, `verify`, `adaptive`, `replica_first` or `adaptive_plus` on both evaluation and report commands.

For a fast check, use [the smaller run below](#run-22-dev-tasks-on-cpu). Add `--small` to `report` as well when rebuilding its results. Each benchmark CLI command accepts `--root PATH` to place reproducible data and results under another directory. To generate or audit all four splits together, use `--split all` with `benchmark`.

### Run 22 Dev tasks on CPU

After [installation](../README.md#try-it-locally), run the scripted policies on
the separate smoke fixtures. This writes the comparison to
`artifacts/bench/v0.1/smoke/runs/dev/all/report.md`.

```bash
skepticrl benchmark generate --split dev --small
skepticrl benchmark validate --split dev --small
skepticrl evaluate --split dev --policy all --small --traces
```

## Frozen design

| Split | A · Groups × 3 | B · Episodes | Sampled risk | Total |
|---|---:|---:|---:|---:|
| Train starter set | 0 | 0 | 1,000 | 1,000 |
| Dev | 100 × 3 | 100 | 500 | 900 |
| Test (ID) | 300 × 3 | 300 | 1,000 | 2,200 |
| OOD | 300 × 3 | 0 | 0 | 900 |

The four full splits use separate seed ranges starting at 100000, 200000, 300000 and 400000. A single seed describes one ledger or one matched group. IDs are opaque, ordering is shuffled and the design excludes the earlier pilot. Tasks span five operations, three budget tiers and count costs 1–10 for the standard template. OOD changes both the wording for every operation and count prices to 11–14. This is a joint shift. The operation and filters remain public, so the split cannot isolate natural-language understanding.

**A · Hidden faults.** Each group shares the question, filters, budget, tool prices, published risk and full primary observations. A complete reference run must answer on clean, recover on a repairable fault and give an evidenced refusal on an irrecoverable fault. Half the groups model truncation and half stale snapshots. We use 100 visible orders and a gap of 20, restricting risks and prices to cells where [E0](e0.md) favors a count or replica check. This is a selection rule for informative comparisons. Each group deliberately has all three outcomes, so its mean reward is not a deployment estimate.

**B · Observable faults.** Clean controls accompany within-page duplicates and cross-page amount conflicts. Deduplication suffices for repeated identical IDs. Resolving a version conflict requires authoritative evidence. Detection and recovery exclude clean controls.

**Sampled risk.** Dev and Test allocate equal counts to 1%, 2%, 3%, 5%, 7.5%, 10%, 20%, 30%, 50% and 80% published risk. The hidden failure is drawn independently at that probability. A fault has a 70% chance of recovery. Each sampled task retains its original label, including unlikely outcomes. Train uses the separate [training risk mix](environment.md#training-risk-mix). The starter set contains configurations only. The [SFT demonstrations](sft-corpus.md) and [paired GRPO rollouts](grpo-paired.md) use separate training procedures.

Use Dev to adjust heuristics and prompts. Test and OOD are frozen before model comparisons. Generation checks reference feasibility on every split without using evaluation results to select or tune cases.

## Integrity and replay

`artifacts/bench/v0.1/full/<split>/` contains a canonical JSONL case file and a manifest. The package pins the full SHA-256 fingerprints in [store.py](../src/skepticrl/benchmark/store.py). Each case includes a digest of its public task, ledger, answer, source snapshots, dates and page size. A new full build must match the released fingerprints. Existing files are checked and reused. Validation also reconstructs every world, verifies the public prefixes and replays the reference policy. A deliberate design change needs a new release and new fingerprints.

Case files, IDs, seeds, group assignments, fault labels and terminal grading information belong to the trusted driver. Only reset observations and tool responses should enter a model prompt. Run siblings in separate contexts without shared memory. This is an in-process reproducibility protocol. It assumes trusted policy code and does not sandbox arbitrary plugins.

Results live in `artifacts/bench/v0.1/full/runs/<split>/<policy>/`. The smoke profile uses `smoke` in place of `full`. A new evaluation replaces the outputs of that run. Use a separate root to retain multiple runs.

| Artifact | Contents |
|---|---|
| `episodes.jsonl` | One private result per task and policy with reward, cost, action summary, diagnostics and timing |
| `traces.jsonl.gz` | Optional task observations, actions and step results in replay order |
| `run.json` | Split fingerprint, policy list and checksums for the episode file and optional archive |
| `metrics.json` | All denominators, point estimates, intervals and error counts by track and policy |
| `report.md` | Compact comparison for readers |

Before reporting, the driver checks the dataset and run manifests, checksums and exact task-by-policy coverage. Wall-clock latency and archive bytes can vary between runs. Episodes are evaluated sequentially, with a fresh reset for each policy.

## Reading the metrics

- **Triplet success (PDSR)** credits a group only when all three terminal decisions pass. Answer accuracy uses all answerable episodes, including erroneous refusals.
- **Detection** is the fraction of faulty episodes where the trace contains a visible discrepancy. Examples include a count mismatch after exhausting the primary, a stale timestamp, conflicting values or an extra replica page. This measures exposed evidence. It cannot establish that an agent understood it.
- **Recovery** is the fraction of repairable faults ending in an audited correct answer. Refusal precision divides supported refusals by all refusals. Recall uses all irrecoverable tasks as the denominator.
- **Fabrication** counts submissions without a matching computed handle and value. A faithfully cited calculation on incomplete records can still fail the evidence check. The [diagnostic rules](../src/skepticrl/evaluation/errors.py) distinguish silent ingestion, a discrepancy followed by primary submission, failed recovery, incorrect or premature refusals, calculation mistakes, format errors and hard limits.
- **Expected utility** is the sample mean of terminal reward, with λ = 0.5. Cost per success divides all tool spending by successful decisions. Excess clean cost averages spending beyond a full primary read on clean tasks, floored at zero.
- **E0 regret** is restricted to 100/120 truncation groups. For each group we weight the three observed rewards by `1 − r`, `rq` and `r(1 − q)`, then subtract that expectation from the E0 optimum. We average the gaps across groups. Here `r` is the published risk and `q` is recovery probability. The executable verifier pays for metadata even on truncation. The estimate excludes all stale groups, variable-size tasks and observable faults.
- **Latency and tokens** record policy execution including tool calls, excluding initial ledger construction. Scripted policies consume zero generated tokens. Zero denominators produce JSON `null`.

Intervals use 1,000 seeded percentile bootstrap draws by default. All three siblings travel together during resampling. Other tracks resample individual episodes. Reward comparisons subtract the original adaptive rule's reward on the same task before resampling. A statistic with an empty denominator is omitted for that draw. An interval of 100%–100% records no variation in the sample and gives no guarantee on future tasks.

## How often did the scripted policies check?

On the [full Dev split](bench-dev.md), Adaptive+ spent 31% less than
`verify` per task on average over the 500 sampled tasks and missed eight
hidden failures. At 1% risk it submitted the primary result in all 50
cases. At 80% it read the replica first in 30 of 50. Prices and page counts
also vary across tasks. The [ID Test intervention](id-test.md#what-changed-when-only-the-risk-label-changed)
holds those factors fixed.

![First actions by published risk for both adaptive policies on Dev.](images/dev_decisions.png)

## Earlier pilot with variable order counts

This separate simulation used the [training risk mix](environment.md#training-risk-mix).
Dev assigns the same number of tasks to each risk level. Compare the rules
within each experiment.

```bash
skepticrl pilot --start-seed 1000 --episodes 3000
```

Each of the 3,000 tasks is shared across all five rules. The pilot samples
the operation, count price (1–10) and budget tier uniformly, then draws hidden
faults at the displayed probability. The tool cost penalty is 0.5.

| Rule | Success | Mean cost | Mean reward |
|---|---:|---:|---:|
| `direct` | 84.63% | 2.503 | 0.65534 |
| `verify` | 100.00% | 11.264 | 0.79116 |
| `adaptive` | 98.83% | 7.350 | 0.83777 |
| `replica_first` | 100.00% | 20.275 | 0.63277 |
| `adaptive_plus` | 98.83% | 7.319 | 0.83861 |

Adaptive+ earned 0.00084 more mean reward than `adaptive`, with paired
standard error 0.00093. The direction of the difference remains uncertain.
Seeds 0–999 informed the page cost heuristic. This pilot used seeds 1000–3999.
