"""Live Full-238 verification and offline validation of the training preflight."""

import json
import math
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents import adapter_probe, sft_service
from ..agents.compact import MODEL_PLAN
from ..benchmark.store import digest, encode
from ..models import hf_behavior
from . import probe_reference
from .grpo_adapter import attach_starting_adapter, training_tokenizer
from .qwen_tokens import EOS

# Never use a new stack's own scores as its baseline.
REFERENCE_SHA256 = "ce3ec3949fd7314073bb0b24a10f69158e740efc152de971d0c287b362cbe14f"


# Hash just the score vectors, position indices and runtime to permit offline
# recomputation without shipping prompts. This is derived from REFERENCE_SHA256.
_SCORE_SHA256 = "17298d05966bb3ada68aea9a07934014e3ab3e5fc136d49b5ae9e21b95f2d8d8"
TRAINING_VERSIONS = {
    "torch": "2.15.0",
    "transformers": "5.27.1",
    "peft": "0.22.0",
    "trl": "1.20.0",
    "accelerate": "1.16.0",
    "tokenizers": "0.23.3",
}


def _check_versions(runtime):
    for name, expected in TRAINING_VERSIONS.items():
        actual = runtime.get(name)
        if name == "torch" and isinstance(actual, str):
            actual = re.sub(r"\+cu[0-9]+$", "", actual)
        if actual != expected:
            raise ValueError(f"Expected {name} {expected} in the isolated training environment")


def _reference(bundle, root, *, plan_sha256=MODEL_PLAN):
    plan = json.loads((bundle / "plan.json").read_bytes())
    sft_service._check_plan(plan)
    if digest(encode(plan)) != plan_sha256:
        raise ValueError("Expected the original step-238 plan")
    ref = probe_reference.validate_reference_plan(
        json.loads((bundle / "reference.json").read_bytes()), plan
    )
    if ref["sha256"] != REFERENCE_SHA256:
        raise ValueError("Expected the original A40 HF reference")
    sft_service._stage(plan, bundle / "train", root)
    return ref


def _load_pinned_base(model_class, cache_dir, dtype):
    if Path(sft_service.BASE).exists():
        raise ValueError("Local path shadows the pinned base")
    snapshot = Path(cache_dir) / "models--Qwen--Qwen3-4B" / "snapshots" / sft_service.PIN
    hf_behavior._verify_shards(snapshot)
    base = model_class.from_pretrained(
        sft_service.BASE,
        revision=sft_service.PIN,
        cache_dir=cache_dir,
        dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
    )
    # Some Transformers configs omit this private field. The offline loader
    # still requests the exact revision whose three shard hashes we verified.
    reported = getattr(base.config, "_commit_hash", None)
    if (
        (reported is not None and reported != sft_service.PIN)
        or base.config.eos_token_id != EOS
        or base.config._attn_implementation != "sdpa"
        or base.dtype != dtype
    ):
        raise ValueError("Unexpected Qwen revision, EOS, attention or dtype")
    return base


def _measure_full(ref, root, *, training):
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import Qwen3ForCausalLM

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Use one visible BF16 CUDA device")
    runtime = {k: version(k) for k in ("torch", "peft", "transformers", "tokenizers")}
    try:
        runtime["trl"] = version("trl")
    except PackageNotFoundError:
        runtime["trl"] = None
    if training:
        runtime["accelerate"] = version("accelerate")
        _check_versions(runtime)
    tokenizer = training_tokenizer()
    runtime.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    base = _load_pinned_base(Qwen3ForCausalLM, HF_HUB_CACHE, torch.bfloat16)
    model = attach_starting_adapter(base.to("cuda:0"), root / "full").eval()
    runtime["adapter_dtypes"] = sorted(
        {str(v.dtype) for k, v in model.named_parameters() if "lora_" in k}
    )
    with torch.inference_mode():
        scores = {p["name"]: probe_reference._score(model, p) for p in ref["probes"]}
    return model, tokenizer, runtime, scores


def _measure(ref, root):
    """The standalone diagnostic can compare other stacks, without enabling training."""
    _, _, runtime, scores = _measure_full(ref, root, training=False)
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
    limits = dict(adapter_probe._LIMITS)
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


def _report(ref, runtime, scores):
    return {
        "schema": "grpo-full-preflight-v1",
        "reference_sha256": ref["sha256"],
        "reference_runtime": ref["runtime"],
        "candidate_runtime": runtime,
        **_compare(ref["probes"], scores),
    }


def _training_report(ref, runtime, scores):
    probes = [{k: p[k] for k in ("name", "positions", "scores")} for p in ref["probes"]]
    return {
        **_report(ref, runtime, scores),
        "schema": "grpo-full-training-preflight-v1",
        "reference_probes": probes,
        "candidate_scores": scores,
    }


def validate_preflight(report):
    """Recompute all training gate decisions. An archived report cannot unlock training."""
    try:
        runtime = report["candidate_runtime"]
        _check_versions(runtime)
        if (
            not isinstance(runtime["gpu"], str)
            or not runtime["gpu"].strip()
            or not re.fullmatch(r"[0-9]+\.[0-9]+", runtime["cuda"])
            or runtime["adapter_dtypes"] != ["torch.float32"]
        ):
            raise ValueError("Expected CUDA and FP32 adapter weights")
        ref = {
            "probes": report["reference_probes"],
            "runtime": report["reference_runtime"],
        }
        if digest(encode(ref)) != _SCORE_SHA256:
            raise ValueError("Unexpected A40 reference scores")
        ref["sha256"] = REFERENCE_SHA256
        expected = _training_report(ref, runtime, report["candidate_scores"])
        # The Pod and the Mac can round exp() differently in the last bits.
        # The actual gate decisions and thresholds must still agree exactly.
        for name, values in expected["forced_tool_name_probability"].items():
            stored = report["forced_tool_name_probability"][name]
            for k, value in values.items():
                if type(stored[k]) is not float or not math.isclose(
                    value, stored[k], rel_tol=1e-14, abs_tol=1e-15
                ):
                    raise ValueError("Changed forced tool probability")
                values[k] = stored[k]
        if encode(report) != encode(expected):
            raise ValueError("Preflight summary differs from recorded probe scores")
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Full training preflight: {exc}") from exc
    if not expected["passed"]:
        raise ValueError(
            f"Full training probe mismatch (RMSE {expected['rmse']['full']:.5f}, "
            f"max {expected['max_absolute']:.5f}, identity {expected['identity_ok']})"
        )


def load_verified_full(bundle: Path):
    """Return the very same policy and tokenizer used in the live CUDA probe."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref = _reference(bundle, root)
        model, tokenizer, runtime, scores = _measure_full(ref, root, training=True)
    report = _training_report(ref, runtime, scores)
    validate_preflight(report)
    return model.train(), tokenizer, report
