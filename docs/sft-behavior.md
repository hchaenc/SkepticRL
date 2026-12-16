# Week 3D.3B.1 · HF and vLLM behavior check

**Does the Selective adapter still seek evidence when it chooses its own tools?** Compare the same Base, Full and Selective weights in Transformers with PEFT (HF) and in vLLM on one GPU. This is a prospective engineering check on synthetic cases. The [frozen plan](data/sft-behavior-plan.json) precedes any unforced model rollouts on these cases.

## Why run this check

In the earlier four-process diagnostic, Selective exceeded the original RMSE limit both alone (0.628 and 0.582) and alongside Full (0.664 and 0.653). Base scored 0.585 in both dual runs. Full scored 0.148 and 0.108. Those values use the original A40 reference. For Selective, two first tokens of `count_orders` accounted for 90.91% of squared error against **same-card 5090 HF** across both serving configurations and repeats of candidate scoring. These were forced continuations. They locate an error without estimating how often a policy will choose that tool. The repeats shared a service process within each configuration.

Three checks answer different questions.

1. **Identity.** Verify the pinned revision, both step-238 checkpoints, the four staged LoRA files, the recorded command and all three live model names. At all 33 positions per arm, the intended reference must beat the nearest alternative by at least 0.01 RMSE and have at most 80% of its RMSE. Save the complete distance matrix in `identity.json`. A wrong alias, file or ambiguous profile blocks vLLM behavior collection. Guard against swapped, duplicated and missing adapters with [negative controls](../tests/test_probe_diagnostics.py).
2. **Numerical agreement.** Retain the original per-arm RMSE limit of 0.25 and maximum absolute error of 1.0 in natural log units. Keep all positions, including the two large errors. A miss permits this diagnostic alone. It continues to block the [formal probe](sft-evaluation.md#run-the-paired-evaluation-after-training).
3. **Behavior.** Run the shared agent loop and evidence grader. Compare tool decisions and outcomes on paired cases without prescribing any intermediate action. Only a fresh, successful `sft-probe` can supply a proof for the original Dev protocol. The behavior command never writes one.

## Fixed cohort and sampling

The [case generator](../src/skepticrl/agents/behavior_cases.py) uses seeds 8,300,000 through 8,300,023 outside the task splits. Each ledger has two versions, with only the disclosed failure rate changed between 1% and 80%. Each block of 12 contains four clean, four recoverable and four unavailable worlds. In each family two fit on one primary page, one needs two pages and one needs three. Conflicts introduce an extra row, so page matching applies at the family level. All have a wide budget. This deliberate case mix does not estimate deployment prevalence or utility.

| Per model and backend | Ledgers | Risk versions | Draws per version | Episodes |
|---|---:|---:|---:|---:|
| Greedy | 24 | 2 | 1 | 48 |
| Sampling on the first block | 12 | 2 | 8 | 192 |
| Total | 24 unique | | | 240 |

Three arms give 720 episodes per backend and 1,440 in total. Greedy runs use temperature 0 and seed 42. Sampling uses the [GRPO contract](../src/skepticrl/training/grpo_protocol.py), temperature 0.7, top-p 1.0 and no top-k filter. The [schedule](../src/skepticrl/agents/behavior_study.py) hashes the ledger and draw index to assign distinct seeds shared by both risks, arms and backends. A shared seed identifies a pair. The two samplers can consume randomness differently.

Use Standard AB, thinking disabled, 512 generated tokens per turn, 4,096 per episode and two format retries. Run one request at a time on both sides to limit batch effects. This differs from the four-worker Dev collection. The comparison includes chat rendering, Hermes call parsing, EOS accounting and the sampler. A gap alone cannot isolate the attention or LoRA kernel.

## Decision criteria fixed before collection

Apply every row separately to Base, Full and Selective. Equality with a limit passes. Use raw counts and unrounded gaps. All differences in rates are vLLM minus HF.

| Screen | Eligible per arm | Flag if exceeded |
|---|---:|---|
| Greedy disagreement on first decision, evidence receipt or success, each | 48 | 4 pairs |
| Greedy disagreement on valid refusal | 16 unavailable | 2 pairs |
| Greedy disagreement on false refusal | 32 answerable | 2 pairs |
| Greedy disagreement on any format error | 48 | 2 pairs |
| Sampled first count, evidence receipt or success, each | 192 | 10 percentage points in absolute value |
| Sampled valid and false refusal, separately | 64 unavailable and 128 answerable | 10 points |
| Sampled any format error | 192 | 5 points |
| Sampled first count, evidence receipt or success, within each risk | 96 | 15 points |

The first decision skips primary reads, merges, reviews and rejected formats. No decision is its own category. First count means that decision was `count_orders`. A check requires a count, a primary freshness receipt or an actual replica page. A valid refusal requires the grader's evidence-backed abstention on an unavailable case. Any abstention on an answerable case is a false refusal. Format errors include recovered attempts. Failed and truncated episodes remain in the cohort.

An additional guard catches a large proportional loss on an uncommon choice. When either backend has at least 10 sampled first counts, flag the arm if the smaller count is less than half of the larger. This catches a change from 12 to 2 even though the absolute gap is only 5.2 points. The limits are engineering tolerances. Small strata and repeated draws cannot establish statistical equivalence. Descriptive 95% intervals resample paired ledgers with replacement 1,000 times using seed 42, keeping both risks and every draw together. The sampled refusal interval has only four independent unavailable ledgers.

Apply the [decision rules](../src/skepticrl/evaluation/behavior_agreement.py) in order after identity passes.

| Output | Next action |
|---|---|
| `review_backend` | Any flag on any arm. Pause cross-backend claims. Investigate the serving stack or use one common backend for all arms in a revised protocol. |
| `insufficient_signal` | No flags, but an arm has zero sampled checks on both sides or Selective has fewer than 10 sampled first counts on each side. Design a separate replication before inferring agreement. |
| `deployment_only_review` | Behavior clears the screen but an original absolute limit failed. Any vLLM-only study needs a separate prospective protocol and must disclose the drift. Original Dev collection stays blocked. |
| `eligible_for_fresh_preflight` | All checks clear. Run the original proof and preflight on the actual evaluation service before collecting Dev. |
| `diagnostic_only` | Scripted rehearsal only. No model inference or eligibility decision. |

No outcome selects an SFT arm, triggers Weighted SFT or changes the [GRPO pilot criteria](sft-exploration.md#frozen-pilot-criteria).

## Local rehearsal

Run in the repository root. The public plan, mock run and mock replay use the base install. Keep all archives under ignored `artifacts/`.

```bash
skepticrl sft-behavior --plan
skepticrl sft-behavior --collect mock --out artifacts/3d3b/mock
skepticrl sft-behavior --replay --out artifacts/3d3b/mock
```

Both mock columns use the same script on each slot. Identical counts check the plumbing. No Dev, Test or OOD cases are loaded.

## Later GPU run

Use one BF16 GPU for both phases, two isolated Python environments and a fresh private job directory. Keep the frozen training protocol and token artifacts at their normal repository-relative paths. Copy both full training handoffs under `artifacts/3d3/train`, the original reference under `artifacts/3d3/reference.json` and the [pinned tokenizer](sft-tokens.md) under its normal artifact directory. Two adapter files alone are insufficient for the client. Use the same model cache for both environments, with the pinned revision and three safetensor shards already present.

**1. HF control.** In the locked train environment, validate inputs first. Generate the distinct launch plan with `sft-eval`. The behavior plan has a different schema.

```bash
mkdir -p artifacts/3d3b
TRAIN=artifacts/3d3/train
REF=artifacts/3d3/reference.json
OUT=artifacts/3d3b/paired
skepticrl sft-behavior --plan --checkpoints "$TRAIN" --reference "$REF"
skepticrl sft-eval --plan --checkpoints "$TRAIN" > artifacts/3d3b/service-plan.json
skepticrl sft-behavior --collect hf --out "$OUT" --checkpoints "$TRAIN" --reference "$REF"
```

Wait for `HF COMPLETE` and process exit. HF uses local files, verifies the shard bytes, loads BF16 with SDPA and checks each active PEFT adapter against its original tensors. It records generated token IDs and text.

**2. Service.** In a separate shell in the [vLLM 0.33.0 environment](agents.md), launch the original loopback service. The launcher needs network access for the revision check. Keep the server running through phase 3.

```bash
bash scripts/serve_qwen.sh --sft-plan artifacts/3d3b/service-plan.json \
  --train artifacts/3d3/train --record artifacts/3d3b/launch.json
```

**3. Client.** On the same GPU host, use the **train environment** from phase 1 so the pinned tokenizer can regrade HF episodes. Wait for port 8000 to be ready. The command checks the GPU UUID, service inventory and staged files before collecting. It checks them again before sealing the vLLM archive.

```bash
skepticrl sft-behavior --collect vllm --out "$OUT" --checkpoints "$TRAIN" \
  --reference "$REF" --launch artifacts/3d3b/launch.json
```

After a client interruption repeat its command with identical inputs. Each completed episode is replayed before reuse. A server restart changes the launch ID. For a new service, use a fresh launch filename and a fresh paired directory. To reuse the same GPU's verified HF side, copy only `experiment.json`, `hf.json`, `hf-complete.json` and `hf/` to that directory. Preserve the failed job. A failed final service check rejects the vLLM side.

**4. Offline verification.** Save the paired directory and launch record with the original private inputs. From an environment with the pinned SFT tokenizer and training handoff, set the same path variables as phase 1. Replay needs no running server or GPU.

```bash
skepticrl sft-behavior --replay --out "$OUT" --checkpoints "$TRAIN" \
  --reference "$REF" --launch artifacts/3d3b/launch.json
```

Read `report.md` and `report.json` under the paired directory. The verifier reconstructs requests, tool observations, evidence and final grades. It also checks the generated HF tokens against the archived responses and recomputes the distance matrix. Local hashes detect inconsistent artifacts under a trusted launcher. They cannot independently attest GPU memory. Keep launch paths, UUIDs, responses, weights and private reference data out of Git.
