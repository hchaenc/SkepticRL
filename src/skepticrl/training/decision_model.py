"""Offline Full 238 initialization and score-only proof for each SFT continuation."""

from ..agents import sft_service
from ..benchmark.store import digest, encode
from ..models import hf_behavior
from . import decision_gpu, decision_plan, grpo_preflight, probe_reference
from .corpus import _digests
from .grpo_adapter import attach_starting_adapter

# Rank-16 Qwen3-4B LoRA, as in docs/data/sft-gpu-pilot.json.
_TRAINABLE = 33_030_144


def _proof(frozen, runtime, reference, scores):
    if (
        digest(encode(frozen)) != decision_plan.PLAN_SHA256
        or set(runtime) != {*hf_behavior.STACK, "gpu", "uuid"}
        or any(runtime[k] != v for k, v in frozen["stack"].items())
        or not isinstance(runtime["gpu"], str)
        or not runtime["gpu"].strip()
        or not runtime["uuid"].startswith("GPU-")
        or digest(encode(reference)) != grpo_preflight._SCORE_SHA256
    ):
        raise ValueError("Unexpected continuation plan, runtime or A40 reference")
    gate = decision_gpu._gate(reference, scores)
    # These derived exp() values can vary across machines and do not enter the gate.
    gate.pop("forced_tool_name_probability")
    return {
        "schema": "decision-full-preflight-v1",
        "runtime": runtime,
        "start": frozen["start"],
        "trainable_parameters": _TRAINABLE,
        "reference": reference,
        "scores": scores,
        "gate": gate,
    }


def check(frozen, proof):
    """Recompute the Full gate without the private bundle, tokenizer or CUDA."""
    try:
        expected = _proof(frozen, proof["runtime"], proof["reference"], proof["scores"])
        if encode(expected) != encode(proof):
            raise ValueError("Full preflight differs from the recorded measurements")
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid continuation preflight: {exc}") from exc


def _policy(frozen, adapter):
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import Qwen3ForCausalLM

    seed = frozen["training"]["seed"]
    torch.manual_seed(seed)
    base = grpo_preflight._load_pinned_base(Qwen3ForCausalLM, HF_HUB_CACHE, torch.bfloat16)
    base.to("cuda:0")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(seed)
    # Populate FP32 trainable tensors directly. Loading the inference adapter first
    # would round the parent through BF16 before the first optimizer step.
    model = attach_starting_adapter(base, adapter)
    hashes = _digests(adapter, sft_service.FILES)
    if any(hashes[name] != frozen["start"][key] for name, key in sft_service.FILES.items()):
        raise ValueError("Full parent files changed during initialization")
    params = [p for p in model.parameters() if p.requires_grad]
    if (
        not model.is_gradient_checkpointing
        or sum(p.numel() for p in params) != _TRAINABLE
        or any(p.dtype != torch.float32 for p in params)
    ):
        raise ValueError("Expected checkpointing and all FP32 Full LoRA parameters")
    return model


def load(frozen):
    """Always re-probe the same model that will train, including before a resume."""
    import torch

    if digest(encode(frozen)) != decision_plan.PLAN_SHA256:
        raise ValueError("Continuation requires the frozen 4D plan")
    runtime = hf_behavior._runtime()
    ref, adapter = decision_gpu.reference(decision_gpu.BUNDLE)
    model = _policy(frozen, adapter).eval()
    with torch.inference_mode():
        scores = {p["name"]: probe_reference._score(model, p) for p in ref["probes"]}
    reference = {
        "runtime": ref["runtime"],
        "probes": [{k: p[k] for k in ("name", "positions", "scores")} for p in ref["probes"]],
    }
    proof = _proof(frozen, runtime, reference, scores)
    return model.train(), proof
