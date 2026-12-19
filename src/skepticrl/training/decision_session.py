"""Pinned, unmerged step-48 adapters for the Week 4D.3 HF comparison."""

from ..agents import sft_service
from ..benchmark.store import encode
from ..models import hf_behavior
from . import decision_data, decision_gpu, decision_plan, grpo_preflight
from .corpus import _digests

# File digests from the verified Week 4D.2 pair, independent of the supplied directories.
_FILES = {
    "continued_full": {
        "weights_sha256": "64be9433a10765d63729ad85b0423b76d14ea83b4787ab3292b3a9834375affe",
        "adapter_config_sha256": "eed4df1e4efaa4615985da2b0185a24822b9c23d721eaab12cf01ca4e444560e",
    },
    "decision_weighted": {
        "weights_sha256": "848b953067aa08fb455f8263104137cbd9ea7ee8b166c7eb44f73ca41307eea3",
        "adapter_config_sha256": "83302d1ff8621469e91703ac1ad95d4dce99c548de58e9f03205501575a564da",
    },
}
_DEVICE = "cuda"


def _identity():
    return {
        "plan_sha256": decision_plan.PLAN_SHA256,
        "parent": decision_data.public_plan()["start"],
        "arms": {
            arm: {"update": decision_plan.UPDATES, **_FILES[arm]} for arm in decision_plan.ARMS
        },
    }


def _adapter(root, arm):
    path = root / arm / f"step-{decision_plan.UPDATES:06d}" / "adapter"
    if any(p.is_symlink() for p in (root / arm, path.parent, path)):
        raise ValueError(f"Unexpected adapter symlink for {arm}")
    hashes = _digests(path, sft_service.FILES)
    if {field: hashes[name] for name, field in sft_service.FILES.items()} != _FILES[arm]:
        raise ValueError(f"Step-48 adapter checksum mismatch for {arm}")
    return path


def handoff(root):
    """Check both final adapters on CPU. The GPU needs no optimizer or training data."""
    for arm in decision_plan.ARMS:
        _adapter(root, arm)
    return _identity()


def check_proof(proof):
    """Recompute the parent gate on CPU from the pinned Full reference and saved scores."""
    try:
        runtime = proof["runtime"]
        if (
            set(proof) != {"schema", "handoff", "runtime", "reference_sha256", "shards", "scores"}
            or proof["schema"] != "decision-eval-hf-v1"
            or encode(proof["handoff"]) != encode(_identity())
            or proof["reference_sha256"] != grpo_preflight.REFERENCE_SHA256
            or proof["shards"] != hf_behavior.SHARDS
            or set(runtime) != {*hf_behavior.STACK, "gpu", "uuid"}
            or any(runtime[k] != v for k, v in hf_behavior.STACK.items())
            or not isinstance(runtime["gpu"], str)
            or not runtime["gpu"].strip()
            or not runtime["uuid"].startswith("GPU-")
        ):
            raise ValueError("Unexpected step-48 pair, parent or runtime")
        reference, _ = decision_gpu.reference(decision_gpu.BUNDLE)
        return decision_gpu._gate(reference, proof["scores"])
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid decision evaluation proof: {exc}") from exc


class Session:
    """Share one probed BF16 base. Each greedy backend activates exactly one adapter."""

    def __init__(self, root):
        import torch

        pair = handoff(root)
        with torch.inference_mode():
            parent, runtime, scores = decision_gpu._session(decision_gpu.BUNDLE)
            self.tokenizer = parent.session.tokenizer
            self.model = parent.session.model
            for arm in decision_plan.ARMS:
                # _attach compares every live PEFT tensor to the file cast to its serving dtype.
                self.model = hf_behavior._attach(self.model, arm, _adapter(root, arm))
                _adapter(root, arm)  # Check the files again after PEFT has read them.
            self.model.requires_grad_(False)
        self.arm = None
        self.proof = {
            "schema": "decision-eval-hf-v1",
            "handoff": pair,
            "runtime": runtime,
            "reference_sha256": grpo_preflight.REFERENCE_SHA256,
            "shards": dict(hf_behavior.SHARDS),
            "scores": scores,
        }

    def backend(self, arm):
        import torch

        if arm not in decision_plan.ARMS:
            raise ValueError("Expected a step-48 continuation arm")
        self.arm = None  # Invalidate prior backends even if activation fails.
        with torch.inference_mode():
            self.model.set_adapter(arm)
            self.model.requires_grad_(False).eval()
            state = self.model.get_model_status()
            if (
                state.enabled is not True
                or state.active_adapters != [arm]
                or state.merged_adapters
                or state.devices.get(arm) != [_DEVICE]
                or state.trainable_params
                or self.model.peft_config[arm].r != 16
            ):
                raise ValueError(f"Expected one active unmerged rank-16 adapter for {arm}")
        self.arm = arm
        return hf_behavior._Backend(self, arm, 0, 1.0)
