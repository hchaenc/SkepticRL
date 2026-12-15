# Week 3C.1 · Qwen3 LoRA training

The local check covers the complete [frozen schedule](sft-protocol.md) and a short offline training run with a random, one-layer Qwen3. The [Qwen3-4B GPU pilot](sft-gpu-pilot.md) subsequently completed on one A40. The rehearsal measures whether the implementation follows the experiment design. It cannot estimate the quality of either supervision strategy.

[Plan and CLI](../src/skepticrl/training/sft.py) · [Model and loss](../src/skepticrl/training/lora.py) · [Training and checkpoints](../src/skepticrl/training/trainer.py)

**Formal runs completed.** Both adapters reached step 238. The [training audit](sft-audit.md) verifies each epoch against the frozen schedule, reports actual compute and bounds required-token errors on the held-out histories.

## Check the inputs

Run from the repository root. A fresh clone needs the private [corpus](sft-corpus.md#reproduce-locally), [token export](sft-tokens.md#reproduce-on-cpu) and [protocol](sft-protocol.md#reproduce-on-cpu). Rebuild them in that order or copy the verified directories to the new machine. Git excludes them. The training command needs only the last two directories and the existing project installation for plan mode.

```bash
skepticrl sft-freeze --check
skepticrl sft-train --mode plan
```

Omitting `--mode` also runs the audit. It reads the pinned file digests, reconstructs the dialogue order, checks the validation fingerprint and walks both supervision masks without loading PyTorch or creating checkpoints. Use `--protocol PATH` and `--tokens PATH` to locate existing exports.

| Two epochs, one call per forward pass | Full | Selective |
|---|---:|---:|
| Training dialogues per epoch | 1,900 | 1,900 |
| Optimizer updates | 238 | 238 |
| Calls with positive weight | 25,354 | 22,602 |
| Forward tokens before padding | 73,268,728 | 65,516,154 |
| Supervised tokens | 1,331,660 | 1,178,740 |

These are CPU counts from the exported examples. To estimate padding for another microbatch size, add `--micro-batch-size 2`. The default is one call. Every update still owns 16 whole dialogues, or 12 for the final group of each epoch.

## Rehearse on CPU

Install the optional training dependencies in the project environment. The three rehearsal commands run offline. The example uses a fresh output root and pauses Full at the first epoch boundary.

```bash
uv sync --locked --inexact --extra train
source .venv/bin/activate
skepticrl sft-train --mode tiny --arm full --out artifacts/rehearsal --stop-after 1
skepticrl sft-train --mode tiny --arm full --out artifacts/rehearsal --resume
skepticrl sft-train --mode tiny --arm selective --out artifacts/rehearsal
```

Tiny uses the first two dialogues of the first training group twice, plus the first four held-out dialogues. It keeps the original token IDs and runs in FP32. There are 4,096 trainable parameters in 14 LoRA tensors. The two updates use the beginning of the formal learning-rate schedule. Both arms start from the same saved weights.

In the local rehearsal, Full processed 28 calls with 1,390 supervised tokens. Selective processed 26 calls with 1,258 supervised tokens. Both scored the same 1,033 validation tokens per epoch, including 931 required and 102 optional tokens. All 14 final Full tensors matched an uninterrupted CPU run exactly after restoring step 1. This result applies to the tested CPU setup. GPU kernels can introduce numerical differences.

## Training recipe

- Load `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` for pilot and train. Use one BF16-capable CUDA device, unquantized base weights, SDPA and non-reentrant activation checkpointing. The exported prompts already have thinking off.
- Use seed 42, LoRA rank 16, alpha 32 and dropout 0. Adapt attention projections `q/k/v/o` and MLP projections `gate/up/down`. Freeze the base parameters.
- Use AdamW, weight decay 0.01 and gradient norm clipping at 1.0. Warm up linearly through update 12 to a learning rate of 0.0001, then decay by cosine to 0.00001 at update 238.
- Right-pad dynamically up to 5,120 positions. Reject overlong examples. Only current assistant targets through EOS contribute to loss. Shift labels and weights together by one position. Project hidden states to vocabulary logits only at positions needed in the batch.
- Sum weighted target losses across microbatches and divide by total target weight for the entire update. Clip gradients and step once. Full uses weight 1. Selective skips standalone optional targets while keeping their history in subsequent prompts. Weighted (0.2) stays in reserve.
- At updates 119 and 238, score all 634 held-out calls for both arms. Report unweighted mean losses over all 32,587 targets and separately over 28,972 required and 3,615 optional tokens. Keep update 238 for the primary comparison and E5. Independently select the follow-up candidate with lower required loss, choosing the earlier epoch on a tie. [Dev behavior checks](training.md#3d--check-readiness-for-grpo) follow training.

## GPU pilot and formal runs

These commands can download model weights and consume GPU time. Use a separate training environment from the inference server. Start with the input checks above and a fresh pilot directory.

```bash
skepticrl sft-train --mode pilot --arm full
skepticrl sft-train --mode pilot --arm selective
```

Pilot exercises groups 1 and 35 from epoch one, including the longest common example (5,015 tokens), then validates on four held-out dialogues. Its local updates are numbered 1 and 2. Verify finite losses and gradients, the shared initialization hash, both validation subsets, device memory and timing before launching full runs. Use a new `--out` root for a different microbatch size. The [pilot measurements](sft-gpu-pilot.md) support keeping the default of one call per forward pass in both formal runs. This short pilot cannot establish the total cost or quality of a full run.

```bash
skepticrl sft-train --mode train --arm full
skepticrl sft-train --mode train --arm selective
```

Check the first 25 updates in `step-000025/progress.json` to review gradient clipping as warmup ends at step 12. Train starts from a fresh shared initialization independent of the pilot. Use the same output root for the pair. The formal schedule retains every group in its frozen order.

### RunPod setup notes

On a mounted volume that rejects ownership changes, extract the Mac archives using `tar --no-same-owner -xzf 3c2-code.tgz` and `tar --no-same-owner -xzf 3c2-data.tgz`. Verify the restored inputs before starting. If the template enables Hugging Face's optional `hf_transfer` package and the training environment lacks it, run `export HF_HUB_ENABLE_HF_TRANSFER=0` in the same shell before loading the model.

## Inspect and resume

The default root is `artifacts/training/v1/lora/`. Keep it on persistent storage. Each mode uses a separate directory with shared `initial/` weights and an `<arm>/` directory per run. Each arm records its configuration, dependency versions, schedule and validation hashes before training.

- `step-000119/adapter/` and `step-000238/adapter/` contain the formal PEFT weights and adapter configuration. Load each adapter with the pinned base model.
- Each saved step also contains `state.pt` (optimizer and PyTorch RNG), `progress.json` (per-update and validation metrics) and `manifest.json` (run and file hashes). The learning rate follows the absolute update number. Keep the entire run directory to resume.
- `summary.json` records the latest deliberate pause or completion, counts, training time, peak allocated CUDA memory, validation and, when applicable, candidate and primary step numbers. Training time excludes model loading, checkpoint writes and validation. Validation time appears separately. Measure total billed runtime separately.

Checkpoints are published by directory rename every 25 updates, at epoch ends and at `--stop-after N`, where N is an absolute update. Repeat the original command with `--resume` and remove the stop limit to continue. A sudden interruption may require replaying work since the last complete save. Resume checks the shared initialization, run configuration, latest checkpoint and previous validation candidates. A changed recipe requires a fresh output root. Keep private training inputs, optimizer states and model weights out of Git.
