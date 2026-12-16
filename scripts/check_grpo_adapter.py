"""Offline Full step-238 preflight in the prospective GRPO environment. No optimizer."""

import argparse
import json
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from skepticrl.agents import adapter_probe, sft_service
from skepticrl.agents.compact import MODEL_PLAN
from skepticrl.benchmark.store import digest, encode
from skepticrl.models import hf_behavior
from skepticrl.training import probe_reference
from skepticrl.training.grpo_adapter import attach_starting_adapter, training_tokenizer
from skepticrl.training.qwen_tokens import EOS

# Never use a new stack's own scores as its baseline.
REFERENCE_SHA256 = "ce3ec3949fd7314073bb0b24a10f69158e740efc152de971d0c287b362cbe14f"


def _reference(bundle, root):
    plan = json.loads((bundle / "plan.json").read_bytes())
    sft_service._check_plan(plan)
    if digest(encode(plan)) != MODEL_PLAN:
        raise ValueError("Expected the original step-238 plan")
    ref = probe_reference.validate_reference_plan(
        json.loads((bundle / "reference.json").read_bytes()), plan
    )
    if ref["sha256"] != REFERENCE_SHA256:
        raise ValueError("Expected the original A40 HF reference")
    sft_service._stage(plan, bundle / "train", root)
    return ref


def _measure(ref, root):
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import Qwen3ForCausalLM

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Use one visible BF16 CUDA device")
    if Path(sft_service.BASE).exists():
        raise ValueError("Local path shadows the pinned base")
    training_tokenizer()
    runtime = {k: version(k) for k in ("torch", "peft", "transformers", "tokenizers")}
    try:
        runtime["trl"] = version("trl")
    except PackageNotFoundError:
        runtime["trl"] = None
    runtime.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    snapshot = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3-4B" / "snapshots" / sft_service.PIN
    hf_behavior._verify_shards(snapshot)
    base = Qwen3ForCausalLM.from_pretrained(
        sft_service.BASE,
        revision=sft_service.PIN,
        cache_dir=HF_HUB_CACHE,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
    )
    if (
        base.config._commit_hash != sft_service.PIN
        or base.config.eos_token_id != EOS
        or base.config._attn_implementation != "sdpa"
        or base.dtype != torch.bfloat16
    ):
        raise ValueError("Unexpected Qwen revision, EOS, attention or dtype")
    model = attach_starting_adapter(base.to("cuda:0"), root / "full").eval()
    runtime["adapter_dtypes"] = sorted(
        {str(v.dtype) for k, v in model.named_parameters() if "lora_" in k}
    )
    with torch.inference_mode():
        scores = {p["name"]: probe_reference._score(model, p) for p in ref["probes"]}
    return runtime, scores


def _compare(probes, observed):
    """Apply the original limits to Full alone. The other arms are reference vectors only."""
    if set(observed) != {p["name"] for p in probes}:
        raise ValueError("Incomplete Full probe set")
    errors = {arm: [] for arm in ("base", *sft_service.ARMS)}
    decisions = {}
    for probe in probes:
        name = probe["name"]
        scores = observed[name]
        if len(scores) != len(probe["positions"]) or not all(map(adapter_probe._valid, scores)):
            raise ValueError(f"Invalid log probabilities for {name}")
        for arm, diffs in errors.items():
            diffs.extend(abs(a - b) for a, b in zip(scores, probe["scores"][arm], strict=True))
        if name.startswith(("direct-", "verify-")):
            # Conditional on a forced tool-call prefix, not a measured behavior rate.
            expected = math.exp(math.fsum(probe["scores"]["full"]))
            actual = math.exp(math.fsum(scores))
            decisions[name] = {
                "reference": expected,
                "observed": actual,
                "delta": actual - expected,
            }
    limits = adapter_probe._LIMITS
    rmses = {arm: math.sqrt(math.fsum(x * x for x in d) / len(d)) for arm, d in errors.items()}
    own, peak = rmses["full"], max(errors["full"])
    other = min(rmses["base"], rmses["selective"])
    identity = other - own >= limits["min_gap"] and own <= limits["max_ratio"] * other
    numerical = own <= limits["rmse"] and peak <= limits["max_absolute"]
    return {
        "passed": identity and numerical,
        "identity_ok": identity,
        "numerical_ok": numerical,
        "limits": limits,
        "rmse": rmses,
        "max_absolute": peak,
        "positions": len(errors["full"]),
        "probe_count": len(probes),
        "forced_tool_name_probability": decisions,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/3d3"))
    args = parser.parse_args(argv)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref = _reference(args.bundle, root)
        runtime, scores = _measure(ref, root)
    result = {
        "schema": "grpo-full-preflight-v1",
        "reference_sha256": ref["sha256"],
        "reference_runtime": ref["runtime"],
        "candidate_runtime": runtime,
        **_compare(ref["probes"], scores),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
