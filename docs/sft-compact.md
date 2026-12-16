# Week 3D.4 · HF development comparison

**Does a fine-tuned agent obtain useful evidence without spending too much on routine tasks?** The [frozen compact plan](data/sft-compact-plan.json) compares the Qwen3-4B base model and the final Full and Selective adapters. All three use the same HF session and greedy decoding. Adaptive+ runs against the same 200 worlds. The [32B Pilot](strong-reference.md) stays separate.

The earlier [synthetic check](sft-behavior.md) returned `deployment_only_review`. The original vLLM numerical check failed for Base and Selective. Under sampling, Selective started with a count on 9/96 high-risk cases in HF and 1/96 in vLLM. This motivated an HF comparison. The original probe thresholds, failures and 800-task protocol remain unchanged. The compact run issues no vLLM proof and makes no GRPO admission decision.

## Observed Dev results

Full succeeded on 193/200 tasks, Selective on 148 and Base on 138. The respective
utilities on 120 deployment tasks were 0.802, 0.533 and 0.529. Adaptive+ earned
0.824 on the same draws. The paired 95% interval for Adaptive+ minus Full
was [−0.017, +0.061]. Full obtained check receipts on 195, 284 and 345 of the
349 shared histories at 1%, 10% and 80%. The 80% minus 1% difference was
+43.0 percentage points [37.8, 48.1]. The low endpoint leaves room to reduce
unnecessary checks. We chose Full for the [Train-only GRPO pilot](grpo-pilot.md).
The Dev diagnostics alone do not establish within-task reward diversity.

## What goes into each estimate

Remove all 100 prompt-selection Pilot tasks from the frozen Dev manifest. Take the first eligible members of each stratum in the original shuffled order, keeping all siblings together. This is a development set. Earlier Base evaluations already covered the remaining Dev tasks. Test and OOD stay untouched.

| Cohort | Selection | Use |
|---|---|---|
| Deployment | 12 per disclosed risk level, 120 total | Average terminal reward including failures, sampled tool cost, low-risk cost, high-risk checks |
| Hidden faults | 10 truncation and 10 stale triplets, 60 tasks | Success on all three members, recovery and refusal |
| Observable | 6 clean controls, 7 duplicate and 7 conflict cases | Successful resolutions by type |
| Risk intervention | 349 eligible clean histories from the 450 non-Pilot deployment draws | Separate single-action response to changing risk |

Selection within the deployment track ignores hidden faults. The fixed sample contains 94 clean tasks, 18 recoverable faults and 8 unavailable cases. Overall success covers all 200 tasks. Valid refusal recall uses 28 unavailable cases across tracks. Any refusal on an answerable task counts toward the false refusal rate over the other 172. A premature refusal on an unavailable task receives no credit. Utility excludes the deliberately balanced triplets and observable cases. For every paired contrast, the sign is right minus left. Adaptive+ minus model measures the remaining utility gap.

Risk bands for multi-turn episodes use 1–5%, 7.5–20% and 30–80%. A check requires a count, a primary timestamp or a replica page receipt. Sampled cost is simulated tool expenditure. The JSON also includes per-skill opportunities, paired intervals, action counts and format failures.

The separate intervention fixes the ledger, primary read history, prices and remaining budgets. Only the advertised risk changes between 1%, 10% and 80%. The 349 histories overlap Dev-200 on 94 tasks. Each model makes 1,047 single decisions, with no repair turn. Invalid actions remain in the denominator. The primary contrast is the within-task change in valid check receipts between 80% and 1%. The middle point describes the shape. No forced tool-name scores are collected. The full study has 600 multi-turn episodes plus 3,141 single decisions. These decisions never enter utility.

Intervals use 1,000 paired bootstrap draws with seed 42. Sample within each track, preserving whole triplets, for multi-turn estimates. Resample entire histories for the intervention. A positive endpoint difference alone does not establish calibration.

## Local preparation

From the repository root, use the [SFT environment and pinned tokenizer files](sft-tokens.md#reproduce-on-cpu). The public plan needs the verified Dev split and no weights. The optional bundle check also validates the tokenizer, the original step-238 plan digest and both PEFT file pairs.

```bash
skepticrl benchmark generate --split dev
skepticrl sft-compact --plan
skepticrl sft-compact --plan --bundle artifacts/3d3
```

The private bundle contains `plan.json` and the two directories `train/{full,selective}/step-000238/adapter/` with `adapter_config.json` and `adapter_model.safetensors`. The model plan was checked locally against the original training records using `sft-eval --plan --checkpoints artifacts/3d3/train`. The collector needs no training dialogues, optimizer state or API credentials.

The scripted rehearsal uses Direct in the Base and Selective slots and Verify in the Full slot. Those labels exercise the archive layout only. Both profiles use real tokenizer accounting to reconstruct the forced primary histories. Smoke selects one triplet, one observable and two deployment cases, plus two histories at three risk levels. Smoke overlaps Dev-200 and serves only to check execution.

```bash
skepticrl sft-compact --collect mock --profile smoke --out artifacts/compact/mock-smoke
skepticrl sft-compact --collect mock --profile dev --out artifacts/compact/mock-dev
skepticrl sft-compact --replay --out artifacts/compact/mock-dev
```

## Separate GPU execution

Use a single BF16 CUDA GPU and the pinned train environment (Torch 2.8.0 with CUDA 12.8, Transformers 4.57.3, PEFT 0.17.1). Keep the [TRL probe](grpo-compatibility.md) in its own environment. The HF loader reads the revision under the Hugging Face cache and verifies all three shard hashes. If this snapshot is missing, prefetch it on the GPU host before using the offline loader.

```bash
HF_HUB_ENABLE_HF_TRANSFER=0 python - <<'PY'
from huggingface_hub import snapshot_download
from skepticrl.agents.sft_service import BASE, PIN
snapshot_download(BASE, revision=PIN, allow_patterns=["*.json", "*.safetensors"])
PY
skepticrl sft-compact --collect hf --profile smoke --bundle artifacts/3d3 \
  --out artifacts/compact/hf-smoke
```

Inspect the smoke report and timings before committing GPU time. No command starts a Pod or stops billing. A separate invocation starts the Dev run.

```bash
skepticrl sft-compact --collect hf --profile dev --bundle artifacts/3d3 \
  --out artifacts/compact/hf-dev
```

Generation uses Standard AB, thinking off, greedy decoding with seed 42, 512 generated tokens per call, 4,096 per episode, 20 calls, a repeat limit of three, two format retries for multi-turn tasks and a cost coefficient of 0.5. Before each adapter runs, the HF loader compares its active tensors with the verified PEFT file. There is no serving alias or weight merge.

## Resume and replay

Repeat the identical collection command on the same GPU to resume. The run binds the profile, cohort, prompts, tools, tokenizer, model plan and runtime. Every saved slot is regraded. Only missing slots of an unfinished run can trigger inference. An interrupted write cannot complete a slot. Use a fresh output directory if the GPU identity or inputs change.

Copy the whole private run directory back to the local checkout. Offline replay uses the pinned tokenizer and Dev split. It verifies the recorded HF token IDs, requests, tool receipts, grades and completion digest without loading model weights.

```bash
skepticrl sft-compact --replay --out artifacts/compact/hf-dev
```

Read `report.md` and `report.json`. Keep raw turns, private case IDs, paths, hardware identifiers and model files out of version control. The aggregate reports can be regenerated from a complete archive.
