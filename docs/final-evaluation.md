# Week 5.0 · Five policies on ID Test

The four workers finished the [final ID Test](id-test.md). The
[aggregate](data/id-test-results.json) keeps the original [paired tables](id-test-tables.md)
separate from the later [deployment reward breakdown](id-test.md#deployment-reward-accounting).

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

## Single-GPU execution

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

The separate `collect` step starts formal inference. Use the full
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

## Serial offline verification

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

## Week 5.1A four-GPU execution

This is an optional execution mode for the same [locked plan](data/id-test-plan.json).
Keep the original HF stack, unmerged adapters and one greedy request at a time
on each device. Four processes in one host share the read-only checkpoint
cache and write separate directories. The serial commands above still work.

### Assignment and verification

The [partitioner](../src/skepticrl/agents/final_parallel.py) sorts units within
each track by SHA-256 of the canonical JSON array
`["id-test-four-way-v1", track, unit]` and assigns positions modulo four.
The unit is a group ID on the paired track and a task ID elsewhere. Assignment
does not depend on risk eligibility, generated answers or completion order.

| Per device | Units | Episodes per model |
|---|---:|---:|
| Deployment | 250 tasks | 250 |
| Observable | 75 tasks | 75 |
| Paired | 75 whole triplets | 225 |
| Total | | 550 |

Each eligible deployment history adds three decisions on its original GPU.
Each worker reconstructs the full cohort fingerprint, then runs Base, Full,
Selective and paired GRPO on its own subset. It also replays Adaptive+.
The original Full gate runs on every card. A shard can have zero eligible
histories. The global panel must be nonempty.

The shared run ID and protocol bind all four partitions. Local experiment
metadata contains the shard number and **global** slot indices. The first
2,200 indices follow manifest order. Later indices follow eligible history
order, then 1%, 10% and 80%. Each slot is bound to its own runtime, model,
task and level. Keep the whole directory private, including `parallel.json`,
the four runtime and probe records and each `complete.json`.

### CPU rehearsal

These Bash commands use only the synthetic Dev fixture. Use a fresh directory
and keep the same 64-character lowercase hex ID for every worker and replay.

```bash
out=artifacts/final/mock-four
run_id=$(python -c 'import secrets; print(secrets.token_hex(32))')
for i in 0 1 2 3; do
  python scripts/evaluate_final.py mock --out "$out" --shard "$i" --run-id "$run_id" &
done
wait
python scripts/evaluate_final.py status --out "$out"
python scripts/evaluate_final.py merge --profile mock --out "$out" --run-id "$run_id"
```

The [regression test](../tests/test_final_parallel.py) compares all report
statistics to serial replay. The receipt digest differs because the parallel
receipt binds four independently sealed archives.

### GPU collection and recovery

Stage the same private inputs as for serial collection. On one host with
four identical BF16 GPUs, assign full UUIDs in a fixed order. Save this map
and the run ID with the job. First run a complete synthetic smoke on each
device in its own directory. Check the Full probes and offline replays.
Review any differences in generated outputs before opening Test.

The example below uses Bash on the GPU host. Use a new job directory.
The first block stops after the synthetic smoke checks. Inspect the four
reports before running the separate collection block.

```bash
job=artifacts/final/four
mkdir -p artifacts/final
mkdir "$job" || exit 1
nvidia-smi --query-gpu=uuid --format=csv,noheader | LC_ALL=C sort > "$job/gpus"
test "$(sort -u "$job/gpus" | wc -l)" -eq 4 || exit 1
python -c 'import secrets; print(secrets.token_hex(32))' > "$job/run-id"
for i in 0 1 2 3; do
  card=$(sed -n "$((i+1))p" "$job/gpus")
  CUDA_VISIBLE_DEVICES="$card" python scripts/evaluate_final.py smoke \
    --paired "$PAIRED" --out "$job/smoke-$i" > "$job/smoke-$i.log" 2>&1 &
done
wait
for i in 0 1 2 3; do
  python scripts/evaluate_final.py check --out "$job/smoke-$i" || exit 1
done
```

After review, use the same block below to resume interrupted workers.
The UUID map must still match. A sealed shard is skipped. Each incomplete
shard replays existing slots and generates only missing ones.

```bash
job=artifacts/final/four
nvidia-smi --query-gpu=uuid --format=csv,noheader | LC_ALL=C sort | cmp - "$job/gpus" || exit 1
run_id=$(cat "$job/run-id")
pids=()
for i in 0 1 2 3; do
  if test -f "$job/results/shard-$i/complete.json"; then continue; fi
  card=$(sed -n "$((i+1))p" "$job/gpus")
  CUDA_VISIBLE_DEVICES="$card" python scripts/evaluate_final.py collect \
    --paired "$PAIRED" --out "$job/results" --shard "$i" --run-id "$run_id" \
    >> "$job/collect-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0 || exit 1
python scripts/evaluate_final.py status --out "$job/results"
```

Transfer the complete job directory to the CPU host with the original tokenizer
and benchmark release. Only the CPU merge writes the global report.

```bash
job=artifacts/final/four
python scripts/evaluate_final.py merge --profile collect \
  --out "$job/results" --run-id "$(cat "$job/run-id")"
```

Merge checks all four seals, distinct GPU identities, matching device models,
the frozen stack and the exact reconstructed partition of the global slots.
It replays every episode, intervention and control, restores the original
order, then calls the serial analysis once for the complete population.
No partial scores are published. Repeating merge rechecks the underlying
files even when a global receipt exists.
