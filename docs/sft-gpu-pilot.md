# Week 3C.2 · Qwen3-4B on one A40

**Use one tool call per forward pass for both formal runs.** Full took 381 seconds at that size and 743 seconds at two calls, with the same 11,294 supervised tokens. Both Full and Selective completed two updates on the same 32 training dialogues. The experiment establishes that the training pipeline works on this GPU. Model quality remains an open question.

[Aggregate measurements](data/sft-gpu-pilot.json) · [CPU audit](../src/skepticrl/training/gpu_report.py) · [Training recipe](sft-training.md) · [Frozen protocol](sft-protocol.md)

## Measurements

The runs used commit `b7d5075`, Qwen3-4B in BF16, thinking disabled, seed 42 and 33,030,144 trainable LoRA parameters. The operator confirmed an NVIDIA A40 and CUDA 12.8 through PyTorch. The logs record the same model revision, adapter initialization hash, schedule hash and validation fingerprint across all runs. Each update accumulated 16 dialogues. The second group included the longest shared sequence of 5,015 tokens.

| Supervision | Calls per forward | Training calls | Supervised tokens | Training time | Tokens/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Full | 1 | 220 | 11,294 | 381.02 s | 1,666 | 10.30 |
| Selective | 1 | 202 | 10,329 | 348.93 s | 1,670 | 10.30 |
| Full | 2 | 220 | 11,294 | 743.06 s | 854 | 12.80 |

Throughput counts all unpadded input and target tokens per training second. Training time excludes loading, validation and checkpoint writes. Peak memory measures PyTorch allocations, including validation, and excludes memory held outside the allocator. Each configuration ran once.

Selective processed 8.2% fewer forward tokens and took 8.4% less training time at size 1. The two throughput measurements were within 0.3% of each other. Selective skipped standalone optional targets while retaining those actions in later context.

## Training and validation checks

| Supervision / size | Training loss, steps 1 → 2 | Pre-clip gradient norm, steps 1 → 2 | Validation loss, all | Required | Optional |
|---|---|---|---:|---:|---:|
| Full / 1 | 0.12516 → 0.12563 | 1.0024 → 1.0413 | 0.08806 | 0.08880 | 0.08126 |
| Selective / 1 | 0.12758 → 0.12177 | 1.0225 → 0.9166 | 0.09054 | 0.09131 | 0.08357 |
| Full / 2 | 0.12390 → 0.12347 | 1.0531 → 1.1519 | 0.08943 | 0.09008 | 0.08352 |

- All six losses and gradient norms were finite. Five norms exceeded the clipping threshold of 1.0, including three of four at size 1. The maximum was 1.152. The optimizer used the clipped gradients.
- The groups correspond to formal updates 1 and 35, replayed as local steps 1 and 2. The learning rates were 8.33e-6 and 1.67e-5. Neither run reached the peak rate of 1e-4 at step 12. Losses on two different groups give little information about convergence.
- Each run scored the same four held-out dialogues, covering 21 calls and 1,033 target tokens (931 required, 102 optional). The Full / 1 required loss was lower by 0.00251 relative to Selective / 1. This small sample cannot rank the strategies or establish whether the agent initiates checks or abstains appropriately.
- Even the two Full runs produced different first-step losses before the first optimizer update. The experiment matches data and normalization across sizes. Numerical equivalence on GPU remains unverified.

## Why keep the smaller microbatch?

Both Full runs processed 634,856 unpadded tokens. Size 2 padded this to 673,878 (+6.15%). In [the loss function](../src/skepticrl/training/lora.py), the output layer projects the union of target positions in each microbatch for every row. Replaying the frozen masks gives 11,294 projected positions at size 1 and 22,588 at size 2. Only 11,294 positions contribute to either loss.

These counts identify extra work. Without kernel profiling or repeated timing trials we cannot attribute the 95% increase in training time to one operation. Size 4 was not tested. Fixing size 1 keeps the comparison consistent and uses the faster observed configuration.

## Formal run decision

Start both arms from the formal run's shared initialization. Preserve the [238-update comparison](sft-protocol.md#matched-updates). Based on each arm's measured throughput and planned forward tokens, the estimated training time is 12.2 hours for Full and 10.9 hours for Selective. This estimate omits overhead and relies on two deliberately selected groups.

At the first scheduled save (step 25), inspect `progress.json` for losses and pre-clip norms across warmup, especially step 12 and the following updates. Re-estimate throughput using all 25 steps. Keep both epoch checkpoints and report the main comparison at step 238. Evaluate behavior separately on Dev.

## Reproduce the audit

Use the [verified training inputs](sft-training.md#check-the-inputs). To repeat the three measurements on a GPU, use these commands from a fresh run directory in the repository. The third measurement uses a separate output root so the two batch sizes cannot share a resume state.

```bash
skepticrl sft-train --mode pilot --arm full --micro-batch-size 1
skepticrl sft-train --mode pilot --arm selective --micro-batch-size 1
skepticrl sft-train --mode pilot --arm full --micro-batch-size 2 --out artifacts/training/v1/lora-mb2
```

For an offline audit, copy only `config.json`, `summary.json` and `step-000002/progress.json` from each of the following directories relative to `artifacts/training/v1/`. Preserve these relative paths under `artifacts/week3c2-metrics/`.

- `lora/pilot/full/`
- `lora/pilot/selective/`
- `lora-mb2/pilot/full/`

```bash
python -m skepticrl.training.gpu_report > artifacts/3c2-audit.json
python -m skepticrl.training.gpu_report --check docs/data/sft-gpu-pilot.json
```

The second command compares the original nine files with the published aggregate. Fresh runs will have different timing and source hashes. The audit checks the recipe, frozen row counts, update order, learning rates, validation coverage, weighted mean across validation subsets, training totals and peak allocations. Each run's source hash covers the canonical JSON array of configuration, summary and progress. These files contain no adapter tensors or optimizer states. GPU checkpoint recovery remains untested.
