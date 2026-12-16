# Week 3D.1 · Dev skill retention

**Qwen3-4B left 33 of 101 paginated backup reads unfinished.** It left 2 of 527 paginated primary reads unfinished. These counts provide a baseline for checking whether supervised training improves backup handling while preserving normal answers.

[Aggregate results and hashes](data/sft-dev-baseline.json) · [Week 2 Dev comparison](dev-extension.md) · [Training protocol](sft-protocol.md) · [Metric definitions in code](../src/skepticrl/evaluation/skills.py)

## What the base model did

The replay covers the original 800 Dev tasks outside the 100-task Pilot. Each policy sees the same snapshots. The 450 risk-sampled tasks determine utility. The other 350 tasks consist of 90 three-task groups and 80 observable tasks, including their clean controls. No fine-tuned results are available yet.

| Measure | Qwen3-4B AB | Direct | Verify | Adaptive+ |
|---|---:|---:|---:|---:|
| Sampled utility | 0.503 | 0.517 | 0.768 | 0.801 |
| Sampled clean successes | 347/349 | 349/349 | 349/349 | 349/349 |
| Sampled fault successes | 0/101 | 0/101 | 101/101 | 93/101 |
| Mean tool cost on sampled clean tasks | 2.91 | 2.49 | 8.90 | 5.16 |
| Complete triplets | 0/90 | 0/90 | 90/90 | 85/90 |
| Cursor errors among eligible episodes | 31/616 | 0/527 | 0/617 | 0/612 |
| Unfinished paginated sources | 35/628 | 0/527 | 0/744 | 0/736 |
| Conflicts resolved | 0/26 | 0/26 | 26/26 | 26/26 |
| Primary freshness checked on stale tasks | 0/148 | 0/148 | 148/148 | 0/148 |
| Valid refusals | 0/121 | 0/121 | 121/121 | 114/121 |
| False refusals | 0/679 | 0/679 | 0/679 | 0/679 |

The base model solved 90/90 clean triplet members and 58/90 recoverable members. It made no valid refusal on the 90 unavailable members. This explains the zero complete-triplet score despite some recovery. On all 800 tasks there were no format errors or truncations. The model received at least one extra piece of evidence in 309 episodes. That count mixes tracks with different fault distributions and page shapes. It cannot show whether the model responds to displayed risk.

## Reading the denominators

- Count a cursor error once per episode for unknown or cross-source cursors. The historical rate is 32/800. One error occurred without a cursor being issued, giving 31/616 among eligible episodes.
- Count a source once per episode if it returned a continuation cursor. A source is unfinished if it never returned a final page. Both sources can count in one episode. Of the 616 eligible episodes, 583 finished every paginated source. A policy that avoids backup reads can have fewer opportunities. Read the rate alongside its denominator and backup receipt rate.
- Conflict recovery requires a graded correct answer across **all** conflict tasks, including episodes that never noticed the conflict. Freshness means a primary timestamp receipt. Count, primary timestamp and backup page receipts are separate. Any one counts as extra evidence. The older `verification_rate` requires both count and primary timestamp. Blocked requests count as attempts only.
- All 121 unavailable cases allow a count proof. A subset of 65 also allows a two-timestamp proof. Either accepted reason earns recall in each eligible population. Count actual use only for the reason the grader accepted. Verify refused correctly in all 65 dual-proof cases using the count proof every time. Its timestamp-proof usage was 0/65 despite recall of 65/65. Never sum the two recall denominators.
- A refusal on any answerable task counts as a false refusal. Direct clean success requires a correct answer with compute as the first decision and no count, metadata or backup attempt. Format-free accuracy excludes every episode with a format error, including recovered ones. Overall success retains all failures.

The four headline metrics use 1,000 paired bootstrap draws with seed 42. Each draw samples separately within track, preserves triplets and is shared across policies. The JSON gives the right arm minus the left arm. Adaptive+ minus base is **0.298** with a 95% interval of **[0.233, 0.354]**. The skill table reports observed counts. A zero-width bootstrap interval on 0/90 triplets leaves uncertainty about future tasks.

## Reproduce locally

Run these commands in the project environment. The default reads the saved `qwen-2e-ab` run and its private trace archive. It regrades every call and executes Direct, Verify and Adaptive+ from scratch. It never starts inference or modifies the source runs.

```bash
skepticrl sft-eval
```

Read `skills.md` and `skills.json` in `artifacts/bench/comparisons/vllm/sft-eval/baseline/`. The public snapshot contains only aggregates and digests. Fresh checkouts can use a scripted fixture offline. This writes separate mock results.

```bash
skepticrl agent-study --stage remaining --backend mock
skepticrl sft-eval --backend mock
```

## Paired skill analysis frozen before the SFT results

The main skill comparison is **Selective minus Full** at update 238. Full minus Base and Selective minus Base provide context. All three arms run on the same service. The original 4B archive remains a historical control and cannot fill the new Base slot.

| Tier | Outcomes | Population |
|---|---|---|
| Primary | Conflict recovery, valid refusal recall, false refusal rate | 26 conflicts, 121 unavailable tasks, 679 answerable tasks |
| Secondary | Primary timestamp receipt, backup receipt, clean success | All 800 tasks for the receipts and 467 clean tasks for success |
| Secondary | Pagination completion, eligible cursor error, unfinished backup | Each arm's own eligible episodes |
| Secondary | Unfinished backup on common tasks | Tasks where **both** arms obtained a backup continuation cursor |

The skill comparisons use the same 1,000 stratified paired draws and seed 42 as the headline metrics. Each rate is recomputed in each draw, including its eligibility count. Report the right arm minus the left arm in percentage points with a percentile 95% interval. Drop draws with an empty denominator on either side only for that contrast. Publish the valid-draw count and leave the interval undefined with fewer than two draws. Treat sparse intervals cautiously. These are pointwise intervals without multiple-comparison adjustment.

For fixed populations, count events present only on the left or only on the right. The event may be an error. Report an exploratory two-sided exact McNemar p-value only if each independent unit contributes at most one eligible episode. For example, two answerable siblings can share a triplet, so false refusals use the cluster bootstrap alone. The shared backup comparison reports discordances without a p-value. Its eligibility depends on both policies.

### Backup paging

| Policy | Backup receipt | Paginated backup opportunities | Unfinished among those opportunities |
|---|---:|---:|---:|
| Historical Base | 281/800 | 101 | 33/101 |
| Direct | 0/800 | 0 | — |
| Verify | 307/800 | 217 | 0/217 |
| Adaptive+ | 313/800 | 209 | 0/209 |

If backup receipt coverage falls, report a change in route choice and leave the paging claim open. Even at equal or higher coverage, check the common-task rate and its interval. A change in task mix can still explain the raw rate. The intersection serves as a diagnostic. A forced common prefix would give a stronger test.

## Run the paired evaluation after training

### 1. Generate the plan locally

Keep the frozen `sft-protocol/` and `qwen3-4b-tokens/` exports under `artifacts/training/v1/`. Each of `train/full/` and `train/selective/` needs its own `config.json`, `summary.json` and `step-000238/`. Keep that step's `manifest.json`, `progress.json` and both PEFT adapter files. Optimizer state stays on the training machine. Adjust `TRAIN` to the download location.

```bash
TRAIN=artifacts/training/v1/lora/train
mkdir -p artifacts/3d1
skepticrl sft-eval --checkpoints "$TRAIN" --plan > artifacts/3d1/plan.json
```

This checks the recipe, shared initialization, 238-step schedule, validation boundaries and checkpoint hashes. The plan contains individual SHA-256 values for `adapter_model.safetensors` and `adapter_config.json`, their combined digest, the pinned model revision and the run name prefixes. Keep the original local copy. Transfer the plan to the GPU host alongside the corresponding adapters. Keep the repository layout for [the launcher](../scripts/serve_qwen.sh) and [its Python helper](../src/skepticrl/agents/sft_service.py).

### 2. Create the independent reference and start one server

After both final checkpoints are available, use the **training environment** on one available BF16 GPU. Run from the project root containing the frozen training exports described above and the [pinned tokenizer](sft-tokens.md). Use an updated checkout with the `train` extra. If the two tokenizer files are elsewhere, pass `--tokenizer PATH`. Keep these files and the reference off Git.

```bash
TRAIN=artifacts/training/v1/lora/train
skepticrl sft-probe-reference --checkpoints "$TRAIN" --out /workspace/reference.json
```

[The reference generator](../src/skepticrl/training/probe_reference.py) loads the pinned Qwen3-4B base with Transformers before attaching the two unmerged LoRAs using PEFT. It checks the loaded parameters against the adapter files. Seven synthetic scenarios independent of Dev, Test and OOD supply 16 fixed tool-name continuations, including alternatives, with 33 scored token positions per model. The reference binds the exact token sequences, tokenizer hashes, runtime, model revision and both adapter hashes. Generate it once per checkpoint pair before allocating GPU memory to vLLM. If the server runs on a different machine, copy the reference from the training host to the local client.

Switch to the **serving environment** after the reference process exits.

Use the [vLLM 0.33.0 environment](agents.md) with Python 3.12 and one visible BF16 GPU. Set `TRAIN` on the host to the directory containing `full/` and `selective/`. For serving alone the two adapter files per arm suffice. Assume the transferred plan is at `/workspace/plan.json`. Run from the repository root.

```bash
TRAIN=artifacts/training/v1/lora/train
bash scripts/serve_qwen.sh --sft-plan /workspace/plan.json --train "$TRAIN" \
  --record /workspace/launch.json --dry-run
```

The dry run checks both files per adapter and the PEFT recipe locally. It prints a preview with a placeholder launch ID and creates no record. For the real launch, use a new record filename on each start.

```bash
bash scripts/serve_qwen.sh --sft-plan /workspace/plan.json --train "$TRAIN" \
  --record /workspace/launch.json
```

The launcher stages read-only copies in a private directory next to the record and hashes the exact copies used in the command. A mismatched file, revision, target module set or rank stops startup. Base runs without an adapter. Full and Selective use separate unmerged modules on the same BF16 server, with `--enable-lora --max-loras 2 --max-lora-rank 16 --lora-dtype bfloat16`. The server binds to loopback. See [vLLM LoRA serving](https://docs.vllm.ai/en/v0.33.0/features/lora/) and [engine arguments](https://docs.vllm.ai/en/v0.33.0/configuration/engine_args/).

The launcher records the command arguments, plan, environment switches, GPU and software versions immediately before executing vLLM. All three served names and run IDs include a fresh launch ID. The client checks model availability and the name returned with each completion. These checks catch stale tunnels and incorrect paths. They establish file provenance under a trusted launcher. They cannot attest the contents of GPU memory. Keep the launch record private because it includes host paths. Wait for the server to be ready before collecting data.

### 3. Check runtime scores and collect from the local machine

Copy `/workspace/launch.json` and `/workspace/reference.json` to `artifacts/3d1/` on the local client. Forward local port 8001 to the server's loopback port 8000 over SSH. From the same local shell as step 1, create a **fresh proof for each server launch**. Keep the same endpoint for collection.

```bash
LAUNCH=artifacts/3d1/launch.json
PROOF=artifacts/3d1/proof.json
URL=http://127.0.0.1:8001/v1
skepticrl sft-probe --checkpoints "$TRAIN" --launch "$LAUNCH" --reference artifacts/3d1/reference.json --base-url "$URL" --out "$PROOF"
```

The [client](../src/skepticrl/agents/adapter_probe.py) sends the identical prompt token IDs in 48 non-streaming requests to `/v1/completions` with `prompt_logprobs=1` and `return_token_ids=true`. See the [pinned vLLM response fields](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/completion/serving.py#L586-L598). For each served alias, it checks the returned token IDs and measures errors relative to **all three** reference profiles. The provisional limits, in natural log units, are RMSE ≤ 0.25 and maximum absolute error ≤ 1.0 relative to its own reference. RMSE must also beat the closest alternative by at least 0.01 and be at most 80% of that alternative's RMSE.

If the result is ambiguous, check the token sequence, dtype, runtime versions, active weights and alias mapping before continuing. The first BF16 diagnostic exceeded the absolute limits for Base and Selective. Use the [independent behavior screen](sft-behavior.md) to investigate a mismatch without changing these limits. The probe tests functional agreement at selected positions and cannot certify every weight in memory. A missing, inconsistent or mismatched proof blocks the paired runs. The private record embeds the reference and service scores so offline replay can recompute every comparison.

```bash
skepticrl sft-eval --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" --base-url "$URL" --preflight
```

Review all three responses. The following explicit collection step runs 2,400 episodes, 800 per model. It keeps thinking off, temperature zero, seed 42, 512 tokens per turn, two format retries and one client worker. The private run config includes the full verified launch record. Resume interrupted collection by repeating this command against the same live process. A new process gets independent runs for all three arms.

```bash
skepticrl sft-eval --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" --base-url "$URL" --collect
```

### 4. Replay offline

```bash
skepticrl sft-eval --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF"
```

The paired report goes to `artifacts/bench/comparisons/vllm/sft-eval/paired/`. It retains digests and aggregate results. Incorrect launch metadata, a missing arm, mixed settings, a mismatched cohort or a failed replay stops the comparison. The [eight-rollout diagnostic](sft-exploration.md) separately tests exploration before GRPO.
