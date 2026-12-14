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

The two new plans passed 3,000 reference checks. These counts measure scenario availability. Accepted demonstrations and learned policies remain future work.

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

## Next experiment

1. Start with a small Train-only batch and inspect demonstrations for the [observed errors](qwen3-dev.md). Include inexpensive direct answers, same-source pagination, recovery from conflicting versions and evidence-backed refusals.
2. Grade full episodes after termination. Record correctness, evidence validity, cost and reward separately. Keep correct solutions with valid receipts costing at most twice the reference on the same task. Track retention by class and generate additional candidates with fresh indices to reach about 2,000 accepted trajectories.
3. Compare checkpoints with [the frozen AB evaluation](../configs/qwen3-4b-ab.json). For the separate exploration check, sample eight rollouts per Dev task and measure distinct action sequences, reward dispersion, mixed outcomes and cost-only differences before GRPO.
