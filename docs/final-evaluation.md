# Week 5.0 · Five policies on ID Test

The [Week 4D.5 decision](decision-evaluation.md#week-4d5-decision-and-week-5-handoff)
closed training. The [public plan](data/id-test-plan.json) specifies the models,
dataset fingerprint, generation settings and analysis before inference.
It contains no task IDs, eligible-history count or Test results.

| Policy | Role | Execution |
|---|---|---|
| Qwen3-4B Base | Starting point | Frozen HF base |
| Full 238 | **Primary model** | Full supervision, unmerged LoRA |
| Selective 238 | Supervision ablation | Optional routes masked, unmerged LoRA |
| Paired GRPO step 3 | Fixed comparison with its parent Full 238 | Final paired pilot adapter, unmerged LoRA |
| Adaptive+ | Rule reference | Re-execute the public policy in the same tasks |

Report **paired GRPO minus Full** whatever the sign. A positive value means
higher reward for GRPO. The rule gap uses **Adaptive+ minus model**.
The two Week 4D continuations remain Dev experiments. This study has no
checkpoint selection, OOD or interface perturbation stage.

## What each quantity measures

All policies use the same ordered [v0.1 manifest](benchmark.md). Each gets
fresh environments and only public observations. The four models use
Standard AB, greedy decoding, thinking off, seed 42, 512 tokens per turn,
4,096 per episode, 20 tool calls, two format retries, a repeat limit of
three and cost coefficient 0.5. See the [protocol](training.md#evaluation-protocol).

| Population | Unit | Report |
|---|---|---|
| 1,000 deployment tasks | Risk-sampled task | **Primary utility** averages terminal reward including failures. Also show actual faults, success, checks and cost. |
| 900 matched tasks | 300 complete triplets | PDSR requires success on all three members. Show clean, recoverable and unavailable outcomes separately. |
| 300 observable tasks | Individual task | Break out clean, duplicate and conflicting records. |
| All 2,200 tasks | Individual outcome | Success, mean tool cost, evidence, refusal and format diagnostics. The mix deliberately overrepresents faults. |
| Eligible clean deployment histories | One prefix at all three risks | First-action check rates at 1%, 10% and 80%, and the 80% minus 1% gap. |

Build the last panel from scratch on this split. Force a complete primary
scan with any required merge. Exclude non-clean worlds, visible anomalies,
insufficient budget or calls for a count or timestamp, and histories where
a full backup read is infeasible. Reserve compute and submission costs.
The private runner hashes the ordered requests before collecting any
choices. The report gives the actual denominator and JSON exclusion counts.
The 349 histories from Dev play no part here.

Change only the displayed risk on each prefix. Generate one action with
zero retries. Execute it on an isolated copy. A successful count, primary
timestamp or backup receipt counts as a check. Report direct compute,
other and invalid outcomes separately, keeping all in the denominator.
Apply the same prefix and receipt checks to Adaptive+. These extra actions
never contribute to episode utility. The intervention reuses a subset of
deployment histories, so the two analyses share tasks.

Use 1,000 paired percentile bootstrap draws with seed 42. Resample each
track separately, preserving whole triplets. For the risk panel, resample
whole histories across all levels and policies. Report 95% intervals
for the four main episode metrics, the curve and paired differences.
Intervals describe task variation conditional on these checkpoints.
The JSON also contains paired skill comparisons for the four models.
Interpret unfinished backup reads alongside backup coverage and the
subset of shared pagination opportunities.

## Local checks before ID Test

Run from the project root in the project environment. The
[entry point](../scripts/evaluate_final.py) opens only local HF assets.
The public check needs the base installation and verifies both the frozen
plan and its agreement with the Dev verdict. It never loads a benchmark split.

```bash
python scripts/evaluate_final.py plan
```

With the pinned [Qwen tokenizer](sft-tokens.md) and the `sft` extra, run
the complete scripted rehearsal. It creates 22 synthetic Dev smoke tasks
in memory, including two matched triplets. Six clean histories qualify,
giving 22 episodes and 18 one-action decisions per model slot. The model
slots use two scripted behaviors. Their scores carry no model evidence.

```bash
python scripts/evaluate_final.py mock --out artifacts/final/mock
python scripts/evaluate_final.py check --out artifacts/final/mock
```

For the CPU file check use the `train` extra and set `PAIRED` to the
original Week 4C.2 `paired/adapter` directory. The default `--bundle`
is `artifacts/3d3`. It needs `plan.json`, `reference.json` and both
`train/{full,selective}/step-000238/adapter` directories. Each adapter
requires its original `adapter_config.json` and `adapter_model.safetensors`.

```bash
python scripts/evaluate_final.py verify --paired "$PAIRED"
```

Verification checks all six file hashes, the tokenizer, the Full reference
and the paired policy's FP32 tensor digest against the
[published reload](data/grpo-paired-audit.json). The paired checkpoint
came from PEFT 0.22.0. Its ten additional configuration fields are metadata
or inactive settings. After checking those fields and all common settings
including target module membership, use the pinned Full 0.17.1 configuration
in a temporary directory with the original paired weights. The source
files remain unchanged. The loader compares every active PEFT tensor
with its source after the expected dtype conversion and requires a single
active, unmerged, frozen rank-16 adapter.

## Later GPU execution

Stage the pinned Qwen3-4B snapshot in the local HF cache. Use one visible
BF16 GPU with SDPA, Torch 2.8.0, CUDA 12.8, Transformers 4.57.3 and PEFT
0.17.1. The runner verifies all three base shards and the revision.
Use separate private directories for each command. GPU smoke uses the
same synthetic inputs as the mock and exits after the four models and
rule replay. Inspect this report and the Full preflight before collection.

```bash
python scripts/evaluate_final.py smoke --paired "$PAIRED" --out artifacts/final/smoke
python scripts/evaluate_final.py check --out artifacts/final/smoke
```

Only the following separate step starts formal inference. Use the full
published Test manifest and cases under `artifacts/bench/v0.1/full/test`,
or pass the benchmark base directory with `--root`. If these inputs need
to be built, use `skepticrl benchmark generate --split test` when ready
for the formal run. Keep the same release and plan on both machines.

```bash
python scripts/evaluate_final.py collect --paired "$PAIRED" --out artifacts/final/id
```

Base runs first. When activating Full, the runner repeats the original
16 probes over 33 token positions and checks the frozen numerical and
identity limits before collecting Full. Selective and paired GRPO follow.
Each model writes one private compressed file per episode or risk choice.
The rule is deterministic and reruns during verification. It needs no
model files. To inspect file counts without showing scores, run

```bash
python scripts/evaluate_final.py status --out artifacts/final/id
```

After an interruption, repeat the identical collection command on the
same GPU and software stack. Existing files are replayed and graded.
Only missing files trigger inference. Mismatched run metadata, changed
weights, missing original runtime or probe evidence for existing results,
and corrupt files stop the run. A completed directory accepts offline
verification only. A file count alone cannot establish completion.

## Offline verification

After `SEALED`, transfer the entire private run directory including
`complete.json`. Use the original Test manifest and tokenizer with the
`sft` extra on CPU. The check needs no model weights or GPU.

```bash
python scripts/evaluate_final.py check --out artifacts/final/id
```

The verifier reconstructs requests and token prefixes, decodes saved
generated IDs, re-executes tool calls and Adaptive+, verifies recorded
scores and checks all five digests. It writes `report.md` and `report.json`
after a successful replay. Only aggregates and digests enter the reports.
Keep generated tokens, task files, runtime identifiers and adapters private.
