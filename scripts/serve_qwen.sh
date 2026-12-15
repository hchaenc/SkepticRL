#!/usr/bin/env bash
# Run inside an isolated vLLM environment on the GPU host. Never provisions a Pod.
set -euo pipefail

# The SFT path reuses one verified server for a fresh Base and both final adapters.
for option in "$@"; do
    if [[ "$option" == --sft-plan || "$option" == --sft-plan=* ]]; then
        exec python "$(dirname "$0")/../src/skepticrl/agents/sft_service.py" "$@"
    fi
done

model=${MODEL_ID:-Qwen/Qwen3-4B}
case "$model" in
    Qwen/Qwen3-4B)
        revision=${MODEL_REVISION:-main}
        sequences=4
        memory=0.85
        ;;
    Qwen/Qwen3-32B)
        revision=9216db5781bf21249d130ec9da846c4624c16137
        if [[ ${MODEL_REVISION:-$revision} != "$revision" ]]; then
            echo "Use the pinned Qwen3-32B reference revision $revision." >&2
            exit 1
        fi
        sequences=2
        memory=0.90
        ;;
    *)
        echo "Unsupported MODEL_ID. Choose Qwen/Qwen3-4B or Qwen/Qwen3-32B." >&2
        exit 1
        ;;
esac
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
    echo "Usage: serve_qwen.sh [--dry-run]" >&2
    exit 1
fi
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
if len(sys.argv[2]) == 40 and sha != sys.argv[2]:
    raise SystemExit("Resolved revision does not match the pinned model.")
print(sha)
PY
)
fi

cmd=(vllm serve "$model" --revision "$revision"
    --host 127.0.0.1 --port 8000 --dtype bfloat16
    --max-model-len 16384 --max-num-seqs "$sequences" --gpu-memory-utilization "$memory"
    --generation-config vllm --enable-auto-tool-choice --tool-call-parser hermes)

if [[ ${1:-} == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
printf 'Use --revision %s on the evaluation client.\n' "$revision"
exec "${cmd[@]}"
