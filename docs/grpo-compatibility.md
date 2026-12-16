# Week 3D.4 · TRL compatibility on CPU

**Use a separate training environment.** A dependency resolution against the frozen
[SFT stack](../pyproject.toml) failed. [TRL 1.20.0](https://pypi.org/project/trl/1.20.0/)
requires Accelerate ≥1.12.0 while SFT pins 1.10.1. The
[GRPO environment interface](https://huggingface.co/docs/trl/v1.20.0/en/grpo_trainer)
also requires Transformers ≥5.2.0 while SFT pins 4.57.3. Keep the existing HF evaluation
environment and lockfile unchanged.

## Reproduce the two probes

Run from the repository root with the [two pinned tokenizer files](sft-tokens.md)
already present. The install needs package access. The probe itself runs offline on
CPU, reads no model weights or benchmark tasks, and saves no checkpoint. The versions
below were tested on Apple silicon with Python 3.11.1. They are candidates for local
interface checks. CUDA compatibility needs a separate check.

```bash
tmp=$(mktemp -d)
uv venv --python 3.11 "$tmp/trl"
py="$tmp/trl/bin/python"
uv pip install --python "$py" trl==1.20.0 transformers==5.27.1 torch==2.15.0 \
  peft==0.22.0 accelerate==1.16.0 tokenizers==0.23.3 datasets==5.2.0 \
  jinja2==3.1.6 duckdb==2.0.1
uv pip check --python "$py"
PYTHONPATH=src "$py" scripts/check_grpo_compat.py
```

The [script](../scripts/check_grpo_compat.py) prints a JSON summary on stdout and
training logs on stderr. Both interfaces are experimental. The native probe overrides
a private generation method to supply scripted tokens and depends on this TRL release.

| Check | Observed on CPU |
|---|---|
| Native `environment_factory` | Eight distinct order environments received the same clean count task. TRL parsed and dispatched scripted `query_orders`, `compute` and `submit_answer` calls. Four correct results earned +0.98077 each. Four perturbed answers earned −1 each. Every advantage had the expected sign and the unmasked tokens exactly matched the scripted assistant outputs. |
| Template and termination | TRL substituted a training template. With identical Standard AB messages and clarified tool schemas, the two templates gave identical initial prefix IDs and different IDs after one tool reply. The native loop also requested another generation after terminal submission. The script supplied EOS for that turn. |
| Custom `rollout_func` | A randomly initialized one-layer Qwen3 with rank-2 LoRA completed two optimizer steps with eight samples per group. The external marker was masked at the loss boundary. The second rollout saw changed parameters. Maximum absolute adapter changes were about 1.0×10⁻⁶ and 5.0×10⁻⁷. Exact values are machine dependent. |

The custom probe samples one token at temperature 0.7. Its parity selects either Direct
or Verify and the order environment supplies the terminal reward. Both rules solve this
clean task, so the variation comes from tool cost alone. The toy run sets KL weight to
zero. It establishes that the optimizer and callback can exchange data. It supplies no
evidence about learned tool use, risk sensitivity or Qwen3-4B performance.

## Week 4 integration decision

[Week 4A](grpo-local.md) uses the shared order loop with batched HF sampling.
Each assistant turn is scored against its actual prefix. This also covers
malformed generations omitted from the next chat history. All turns in an
episode share its terminal group advantage. The isolated CPU checks include
a frozen starting adapter, sampled KL and adapter reload. The 4B preflight
and GPU pilot remain separate.
