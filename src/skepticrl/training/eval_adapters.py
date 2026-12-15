"""Identify the two final SFT adapters offline without loading optimizer or model state."""

import json
import re
from pathlib import Path

from ..benchmark.store import digest, encode
from .corpus import _digests
from .sft import DEFAULT_OUT, TOKENS, load_plan, settings

_FILES = ("adapter/adapter_model.safetensors", "adapter/adapter_config.json")


def _read(path: Path, *, sha256=None) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid training artifact {path}")
    data = path.read_bytes()
    if sha256 is not None and digest(data) != sha256:
        raise ValueError(f"Training artifact checksum mismatch for {path.name}")
    obj = json.loads(data)
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Expected a nonempty object in {path}")
    return obj


def _steps(rows):
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Missing checkpoint progress")
    return [(r.get("epoch"), r.get("update")) for r in rows]


def _final_adapter(directory, recipe, groups, arm):
    step = recipe["updates"]
    checkpoint = directory / f"step-{step:06d}"
    if any(p.is_symlink() for p in (directory, checkpoint, checkpoint / "adapter")):
        raise ValueError("Expected independent checkpoint directories")
    config = _read(directory / "config.json")
    expected = {**recipe, "arm": arm, "dtype": "bfloat16"}
    initial = config.get("initial_sha256")
    if (
        any(encode(config.get(k)) != encode(v) for k, v in expected.items())
        or not isinstance(initial, str)
        or not re.fullmatch("[0-9a-f]{64}", initial)
    ):
        raise ValueError(f"Wrong training recipe or initialization for {arm}")
    summary = _read(directory / "summary.json")
    completed = {
        "mode": "train",
        "arm": arm,
        "completed": True,
        "initial_sha256": initial,
        "updates": step,
        "primary_update": step,
        "latest": f"{checkpoint.name}/adapter",
    }
    if any(encode(summary.get(k)) != encode(v) for k, v in completed.items()):
        raise ValueError(f"Expected completed {arm} training at update {step}")
    manifest = _read(checkpoint / "manifest.json")
    run_sha = digest(encode(config))
    files = _digests(checkpoint, _FILES)
    recorded = manifest.get("files")
    if (
        manifest.get("run_sha256") != run_sha
        or not isinstance(recorded, dict)
        or not recorded.get("progress.json")
        or any(recorded.get(k) != v for k, v in files.items())
        or any((checkpoint / k).stat().st_size == 0 for k in files)
    ):
        raise ValueError(f"Checkpoint manifest or adapter checksum mismatch for {arm}")
    # All saves for an arm share the run hash. Check the step inside the checksummed file.
    progress = _read(checkpoint / "progress.json", sha256=recorded["progress.json"])
    updates = progress.get("updates")
    validation = progress.get("validation")
    epochs = {g["epoch"]: g["update"] for g in groups}
    if (
        _steps(updates) != _steps(groups)
        or _steps(validation) != list(epochs.items())
        or validation != summary.get("validation")
        or any(v.get("val_targets_sha256") != recipe["val_targets_sha256"] for v in validation)
    ):
        raise ValueError(f"Wrong checkpoint progress for {arm}")
    return {
        "update": step,
        "training_config_sha256": run_sha,
        "initial_sha256": initial,
        "weights_sha256": files[_FILES[0]],
        "adapter_config_sha256": files[_FILES[1]],
        "adapter_sha256": digest(encode(files)),
    }


def final_adapters(train: Path) -> dict:
    """Match the frozen training plan and both exported PEFT files for each arm."""
    plan = load_plan(DEFAULT_OUT, TOKENS, "train")
    recipe = settings(plan, "train", 1)
    adapters = {
        arm: _final_adapter(train / arm, recipe, plan.groups, arm) for arm in ("full", "selective")
    }
    full, selective = adapters.values()
    if full["initial_sha256"] != selective["initial_sha256"]:
        raise ValueError("Full and Selective have different initializations")
    if full["weights_sha256"] == selective["weights_sha256"]:
        raise ValueError("Full and Selective reference identical final weights")
    return adapters
