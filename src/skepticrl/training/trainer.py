"""Run a frozen SFT schedule with shared initialization and atomic PEFT checkpoints."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from ..benchmark.store import digest, encode
from .alignment import select_checkpoint
from .corpus import _digests
from .lora import build_model, train_update, validate

_STATE_FILES = (
    "adapter/adapter_model.safetensors",
    "adapter/adapter_config.json",
    "state.pt",
    "progress.json",
)
_SAVE_INTERVAL = 25


def _adapter(model):
    weights = get_peft_model_state_dict(model, save_embedding_layers=False)
    return {key: value.detach().cpu().contiguous() for key, value in weights.items()}


def _restore_adapter(model, file):
    weights = load_file(str(file))
    set_peft_model_state_dict(model, weights)
    restored = _adapter(model)
    if weights.keys() != restored.keys() or any(
        not torch.equal(value, restored[k]) for k, value in weights.items()
    ):
        raise ValueError("Failed to restore exact LoRA parameters")


def _initialize(model, root: Path, config):
    """Write once per experiment. Every arm loads the exact same initial tensors."""
    path = root / "initial"
    name = "adapter.safetensors"
    if not path.exists():
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "initial"
            stage.mkdir()
            save_file(_adapter(model), str(stage / name))
            initial = {**config, "initial_sha256": _digests(stage, [name])[name]}
            (stage / "config.json").write_bytes(encode(initial))
            stage.rename(path)
    initial = {**config, "initial_sha256": _digests(path, [name])[name]}
    if (path / "config.json").read_bytes() != encode(initial):
        raise ValueError(
            "Initial weights or shared training configuration changed. Use another --out"
        )
    _restore_adapter(model, path / name)
    return initial


def _checkpoint(path, key, model, optimizer, progress, cuda):
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        model.save_pretrained(
            stage / "adapter", safe_serialization=True, save_embedding_layers=False
        )
        state = {
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if cuda else None,
        }
        torch.save(state, stage / "state.pt")
        (stage / "progress.json").write_bytes(encode(progress))
        manifest = {"run_sha256": key, "files": _digests(stage, _STATE_FILES)}
        (stage / "manifest.json").write_bytes(encode(manifest))
        stage.rename(path)


def _verify_checkpoint(path, key):
    manifest = path / "manifest.json"
    if path.is_symlink() or (path / "adapter").is_symlink() or not manifest.is_file():
        raise ValueError("Missing or invalid checkpoint")
    if json.loads(manifest.read_bytes()) != {
        "run_sha256": key,
        "files": _digests(path, _STATE_FILES),
    }:
        raise ValueError("Checkpoint integrity or configuration mismatch")


def _resume(out, key, model, optimizer, cuda):
    latest = max(out.glob("step-*"), default=None)
    summary = out / "summary.json"
    if summary.exists():
        recorded = json.loads(summary.read_bytes())["updates"]
        if latest is None or latest.name < f"step-{recorded:06d}":
            raise ValueError("Latest recorded checkpoint is missing")
    if latest is None:
        return {"updates": [], "validation": []}
    _verify_checkpoint(latest, key)
    progress = json.loads((latest / "progress.json").read_bytes())
    step = len(progress["updates"])
    if latest.name != f"step-{step:06d}" or any(
        entry["update"] != i for i, entry in enumerate(progress["updates"], 1)
    ):
        raise ValueError("Checkpoint update sequence mismatch")
    for entry in progress["validation"]:
        candidate = out / f"step-{entry['update']:06d}"
        if candidate != latest:
            _verify_checkpoint(candidate, key)
    _restore_adapter(model, latest / "adapter" / "adapter_model.safetensors")
    state = torch.load(latest / "state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return progress


def _summary(progress, run, out):
    updates = progress["updates"]
    evaluated = progress["validation"]
    complete = len(updates) == run["updates"]
    result = {
        "mode": run["mode"],
        "arm": run["arm"],
        "completed": complete,
        "updates": len(updates),
        "initial_sha256": run["initial_sha256"],
        "latest": f"step-{len(updates):06d}/adapter",
        "training": {
            key: sum(u[key] for u in updates)
            for key in ("turns", "forward_tokens", "padded_tokens", "labels", "train_seconds")
        },
        "peak_allocated_bytes": max(u["peak_allocated_bytes"] for u in updates),
        "validation": evaluated,
    }
    if complete and run["mode"] != "pilot":
        epoch = select_checkpoint(evaluated, expected_targets=run["val_targets_sha256"])
        result["candidate_update"] = next(
            row["update"] for row in evaluated if row["epoch"] == epoch
        )
        if run["mode"] == "train":
            result["primary_update"] = run["updates"]
    with TemporaryDirectory(dir=out) as tmp:
        summary = Path(tmp) / "summary.json"
        summary.write_bytes(encode(result) + b"\n")
        summary.replace(out / "summary.json")
    return result


def run_training(plan, config, arm, root, *, resume=False, stop_after=None):
    mode = config["mode"]
    base = Path(root) / mode
    out = base / arm
    if out.exists() != resume:
        raise ValueError("Use --resume for an existing arm or a fresh --out for a new run")
    last = stop_after if stop_after is not None else len(plan.groups)
    if not 1 <= last <= len(plan.groups):
        raise ValueError("Invalid stopping update")
    cuda = mode != "tiny"
    model = build_model(config)
    params = [p for p in model.parameters() if p.requires_grad]
    base.mkdir(parents=True, exist_ok=True)
    if resume and not (base / "initial").is_dir():
        raise ValueError("Missing shared LoRA initialization")
    shared = _initialize(
        model,
        base,
        {
            **config,
            "dtype": "bfloat16" if cuda else "float32",
            "trainable_parameters": sum(p.numel() for p in params),
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "peft", "accelerate", "safetensors")
            },
        },
    )
    run = {**shared, "arm": arm}
    key = digest(encode(run))
    if resume:
        if (out / "config.json").read_bytes() != encode(run):
            raise ValueError("Run configuration changed")
    else:
        out.mkdir(mode=0o700)
        (out / "config.json").write_bytes(encode(run))
    optimizer = torch.optim.AdamW(
        params, lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    progress = _resume(out, key, model, optimizer, cuda)
    start = len(progress["updates"])
    if start > last:
        raise ValueError("Cannot rewind a run")
    for group in plan.groups[start:last]:
        step = group["update"]
        epoch_end = step == len(plan.groups) or plan.groups[step]["epoch"] != group["epoch"]
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        metrics = train_update(model, optimizer, plan.examples(group, arm), config, step)
        if cuda:
            torch.cuda.synchronize()
        metrics.update(epoch=group["epoch"], train_seconds=perf_counter() - t0)
        if epoch_end:
            t0 = perf_counter()
            scores = validate(model, plan, config["micro_batch_size"])
            progress["validation"].append(
                {
                    "epoch": group["epoch"],
                    "update": step,
                    **scores,
                    "validation_seconds": perf_counter() - t0,
                }
            )
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if cuda else 0
        progress["updates"].append(metrics)
        if epoch_end or step == last or step % _SAVE_INTERVAL == 0:
            _checkpoint(out / f"step-{step:06d}", key, model, optimizer, progress, cuda)
        print(
            f"Update {step}/{len(plan.groups)}  loss={metrics['loss']:.5f}  lr={metrics['lr']:.3g}",
            flush=True,
        )
    return _summary(progress, run, out)
