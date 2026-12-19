"""One frozen, sequential HF/PEFT session for the four learned Week 5 policies."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..agents import compact, sft_service
from ..benchmark.store import digest, encode
from ..training.corpus import _digests
from . import hf_behavior

PAIRED = "paired_step_3"
PAIRED_TENSORS = "0deac1f88e14d0904ecd2c0a138f012ac5a6fe07512b00b8b6a0941642d306fd"
ARMS = (*compact.ARMS, PAIRED)
_DEVICE = "cuda"
# Original step-238 handoff and the sealed, reload-verified three-update paired run.
_FILES = {
    "full": {
        "weights_sha256": "b6dae9787660604114165eba23cb06a9ea397c8396c99d265c70b0378954237a",
        "adapter_config_sha256": "3a7b7722bce520c893aa8fb5850bf4b9f9e104bf61ce80e4450c78f4ec2b8325",
    },
    "selective": {
        "weights_sha256": "239d2d3e182eb7c296646f5525d7fa5897ca1afb2e53c85f419290bd79bc68a9",
        "adapter_config_sha256": "250ec6c788e1af8c298eb392c1d27f0ee8f190ef3c930250e71e33b570c31bb9",
    },
    PAIRED: {
        "weights_sha256": "439a170a7acf245b1c922a4088055a85cd4d7e6d4dde12825a7b3bd9a3a2ff77",
        "adapter_config_sha256": "d12fc0946b8f8a9c0f388e467e478befda8e4dfcc6d384a5c6b078ae79194d8f",
    },
}


def model_plan():
    """Identities for offline verification without model or tokenizer files."""
    return {
        "model": sft_service.BASE,
        "revision": sft_service.PIN,
        "sft_plan_sha256": compact.MODEL_PLAN,
        "adapters": deepcopy(_FILES),
        "paired_reloaded_sha256": PAIRED_TENSORS,
        "paired_serving_config_sha256": _FILES["full"]["adapter_config_sha256"],
        "shards": dict(hf_behavior.SHARDS),
        "runtime": dict(hf_behavior.STACK),
    }


def _inputs(bundle, paired):
    plan = compact._handoff(bundle)
    for arm in sft_service.ARMS:
        if {key: plan[arm][key] for key in sft_service.FILES.values()} != _FILES[arm]:
            raise ValueError(f"Invalid Week 5 SFT identity for {arm}")
    if paired.is_symlink():
        raise ValueError("Unexpected paired adapter symlink")
    files = _digests(paired, sft_service.FILES)
    if {key: files[name] for name, key in sft_service.FILES.items()} != _FILES[PAIRED]:
        raise ValueError("Expected both original paired step-3 files")

    # PEFT 0.22 wrote extra disabled options. Serve the exact Full 0.17.1 config only
    # if every shared setting matches, including scaling and the set of target modules.
    raw = (bundle / "train/full/step-000238/adapter/adapter_config.json").read_bytes()
    full = json.loads(raw)
    new = json.loads((paired / "adapter_config.json").read_bytes())
    extra = {key: new.pop(key) for key in new.keys() - full.keys()}
    for config in (full, new):
        config["target_modules"] = sorted(config["target_modules"])
    if (
        digest(raw) != _FILES["full"]["adapter_config_sha256"]
        or extra.pop("peft_version", None) != "0.22.0"
        or extra.pop("ensure_weight_tying", None) is not False
        or any(value is not None for value in extra.values())
        or encode(full) != encode(new)
    ):
        raise ValueError("Paired adapter does not match the Full 238 LoRA recipe")
    return plan, raw


def verify_paired_tensors(paired):
    """Match the original FP32 tensors to the published post-reload GRPO audit."""
    from safetensors.torch import load_file

    from ..training.grpo_pilot import tensor_digest

    if tensor_digest(load_file(str(paired / "adapter_model.safetensors"))) != PAIRED_TENSORS:
        raise ValueError("Paired adapter does not match the reloaded Week 4C policy")


def verify_bundle(bundle: Path, paired: Path):
    """Verify all six adapter files locally. No inference or remote access."""
    _inputs(bundle, paired)
    return model_plan()


class Session(hf_behavior.HFSession):
    """Keep the compact HF order, then attach the paired LoRA without merging."""

    def __init__(self, bundle: Path, paired: Path):
        plan, self._config = _inputs(bundle, paired)
        verify_paired_tensors(paired)
        self._paired = paired
        super().__init__(plan, bundle / "train")
        self.model.requires_grad_(False)
        self._index = 0

    def _attach_paired(self):
        # Invalidate the previous backend before any mutation. Only verified
        # safetensors and the reviewed compatibility config reach PEFT.
        self.arm = None
        with TemporaryDirectory() as temp:
            root = Path(temp)
            weights = "adapter_model.safetensors"
            copyfile(self._paired / weights, root / weights)
            if _digests(root, [weights])[weights] != _FILES[PAIRED]["weights_sha256"]:
                raise ValueError("Paired step-3 weights changed before loading")
            (root / "adapter_config.json").write_bytes(self._config)
            self.model = hf_behavior._attach(self.model, PAIRED, root)
        self.arm = PAIRED
        return hf_behavior._Backend(self, PAIRED, 0, 1.0)

    def backend(self, arm):
        if self._index >= len(ARMS) or arm != ARMS[self._index] or self.arm is None:
            raise ValueError("Expected the next Week 5 arm in frozen order")
        backend = self._attach_paired() if arm == PAIRED else super().backend(arm, 0)
        if arm != "base":
            self.arm = None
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
        self._index += 1
        return backend
