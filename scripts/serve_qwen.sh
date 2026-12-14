#!/usr/bin/env bash
# Run inside an isolated vLLM environment on the GPU host. Never provisions a Pod.
set -euo pipefail

model=Qwen/Qwen3-4B
revision=${MODEL_REVISION:-main}
if [[ ${1:-} != --dry-run ]]; then
    command -v vllm >/dev/null || { echo "Activate the vLLM environment first." >&2; exit 1; }
    revision=$(python - "$model" "$revision" <<'PY'
import sys
import torch
import vllm
from huggingface_hub import model_info

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("A CUDA GPU with BF16 support is required.")
print(f"GPU {torch.cuda.get_device_name(0)} | vLLM {vllm.__version__}", file=sys.stderr)
sha = model_info(sys.argv[1], revision=sys.argv[2]).sha
if not sha:
    raise SystemExit("Could not resolve the model revision.")
print(sha)
PY
)
fi

cmd=(vllm serve "$model" --revision "$revision"
    --host 127.0.0.1 --port 8000 --dtype bfloat16
    --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.85
    --generation-config vllm --enable-auto-tool-choice --tool-call-parser hermes)

if [[ ${1:-} == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
printf 'Use --revision %s on the evaluation client.\n' "$revision"
exec "${cmd[@]}"
