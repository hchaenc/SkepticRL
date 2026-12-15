"""Shared SFT launch contract. Also runs standalone inside the GPU's vLLM environment."""

import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import sys
from pathlib import Path

BASE = "Qwen/Qwen3-4B"
PIN = "1cfa9a7208912126459214e8b04321603b3df60c"
ARMS = ("full", "selective")
FILES = {
    "adapter_model.safetensors": "weights_sha256",
    "adapter_config.json": "adapter_config_sha256",
}
ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "0"}


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _check_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"base", *ARMS}:
        raise ValueError("Expected exactly base, full and selective")
    for label, entry in plan.items():
        if not isinstance(entry, dict) or entry.get("revision") != PIN:
            raise ValueError(f"Expected the pinned Qwen3-4B revision for {label}")
        if label == "base":
            if entry.get("model") != BASE or entry.get("run_id") != "sft-base-238":
                raise ValueError("Expected a fresh Base control")
            continue
        hashes = {f"adapter/{file}": entry.get(field) for file, field in FILES.items()}
        if not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()):
            raise ValueError(f"Invalid adapter file hashes for {label}")
        sha = _digest(hashes)
        if (
            entry.get("update") != 238
            or entry.get("adapter_sha256") != sha
            or entry.get("model") != f"sft-{label}-238-{sha}"
            or entry.get("run_id") != f"sft-{label}-238-{sha[:16]}"
        ):
            raise ValueError(f"Unexpected adapter identity for {label}")
    if plan["full"]["weights_sha256"] == plan["selective"]["weights_sha256"]:
        raise ValueError("Adapters must have different weights")


def names(plan, launch_id):
    # A new namespace per server process prevents a stale tunnel from passing the model check.
    return {
        "base": f"sft-base-238-{launch_id}",
        **{arm: f"{plan[arm]['model']}-{launch_id}" for arm in ARMS},
    }


def _command(plan, launch_id, root, python):
    aliases = names(plan, launch_id)
    return [
        python,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        BASE,
        "--revision",
        PIN,
        "--served-model-name",
        aliases["base"],
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.85",
        "--generation-config",
        "vllm",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--enable-lora",
        "--max-loras",
        "2",
        "--max-lora-rank",
        "16",
        "--lora-dtype",
        "bfloat16",
        "--lora-modules",
        *(f"{aliases[a]}={root / a}" for a in ARMS),
    ]


def _stage(plan, train, root=None):
    """Hash the exact files to be served, isolating them from subsequent training writes."""
    for arm in ARMS:
        source = train / arm / "step-000238" / "adapter"
        if any(p.is_symlink() for p in (train / arm, source.parent, source)):
            raise ValueError(f"Unexpected symlink for {arm}")
        if root:
            (root / arm).mkdir(mode=0o700)
        for filename, key in FILES.items():
            path = source / filename
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or invalid {arm} {filename}")
            if root:
                path = shutil.copyfile(path, root / arm / filename)
                path.chmod(0o400)
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != plan[arm][key]:
                raise ValueError(f"SHA-256 mismatch for {arm} {filename}")
        directory = root / arm if root else source
        config = json.loads((directory / "adapter_config.json").read_bytes())
        expected = {
            "r": 16,
            "peft_type": "LORA",
            "base_model_name_or_path": BASE,
            "revision": PIN,
            "lora_alpha": 32,
            "lora_dropout": 0.0,
            "bias": "none",
        }
        targets = ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]
        if (
            not isinstance(config, dict)
            or any(config.get(k) != v for k, v in expected.items())
            or not isinstance(config.get("target_modules"), list)
            or sorted(config["target_modules"], key=str) != targets
        ):
            raise ValueError(f"Expected pinned rank-16 LoRA recipe for {arm}")


def _runtime():
    from importlib.metadata import version

    import torch
    from huggingface_hub import model_info

    if Path(BASE).exists():
        raise ValueError("A local directory would shadow the pinned base model")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("A CUDA GPU with BF16 support is required")
    if model_info(BASE, revision=PIN).sha != PIN:
        raise ValueError("Resolved revision differs from the pinned base")
    return {
        "vllm": version("vllm"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


def launch_record(plan, launch_id, root, runtime, python):
    """Reconstruct the command from the checked plan on both the server and the client."""
    _check_plan(plan)
    if not isinstance(launch_id, str) or not re.fullmatch("[0-9a-f]{24}", launch_id):
        raise ValueError("Invalid launch ID")
    if not isinstance(python, str) or not Path(python).is_absolute():
        raise ValueError("Expected an absolute Python executable path")
    if not root.is_absolute() or root.name != f"adapters-{launch_id}" or "=" in str(root):
        raise ValueError("Invalid service adapter directory")
    if (
        not isinstance(runtime, dict)
        or set(runtime) != {"vllm", "torch", "cuda", "gpu"}
        or any(not isinstance(v, str) or not v for v in runtime.values())
        or runtime["vllm"].split("+")[0] != "0.33.0"
    ):
        raise ValueError("Use vLLM 0.33.0 and record the GPU, CUDA and torch versions")
    record = {
        "schema": "sft-service-v1",
        "launch_id": launch_id,
        "plan": plan,
        "runtime": runtime,
        "adapter_root": str(root),
        "env": ENV,
        "python": python,
        "argv": _command(plan, launch_id, root, python),
    }
    return {**record, "sha256": _digest(record)}


def read_launch(path, plan):
    saved = json.loads(path.read_bytes())
    if (
        not isinstance(saved, dict)
        or not isinstance(saved.get("adapter_root"), str)
        or not saved["adapter_root"]
    ):
        raise ValueError("Invalid SFT launch record")
    expected = launch_record(
        plan,
        saved.get("launch_id"),
        Path(saved["adapter_root"]),
        saved.get("runtime"),
        saved.get("python"),
    )
    if _encode(saved) != _encode(expected):
        raise ValueError("SFT launch record differs from the checked plan or command")
    return expected


def main():
    p = argparse.ArgumentParser(description="Serve the frozen Base and both step-238 adapters")
    p.add_argument("--sft-plan", required=True, type=Path)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--record", required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    try:
        plan = json.loads(args.sft_plan.read_bytes())
        _check_plan(plan)
        launch_id = "0" * 24 if args.dry_run else secrets.token_hex(12)
        root = args.record.resolve().parent / f"adapters-{launch_id}"
        if args.dry_run:
            _stage(plan, args.train)
            print(shlex.join(_command(plan, launch_id, root, sys.executable)))
            return
        if args.record.exists() or args.record.is_symlink():
            raise ValueError("Choose a new launch record path for each service start")
        root.mkdir(mode=0o700, parents=True)
        try:
            _stage(plan, args.train, root)
            os.environ.update(ENV)
            record = launch_record(plan, launch_id, root, _runtime(), sys.executable)
            with args.record.open("xb") as f:
                f.write(_encode(record) + b"\n")
        except Exception:
            shutil.rmtree(root)
            raise
        print(f"Launch fingerprint {record['sha256']}", flush=True)
        os.execv(sys.executable, record["argv"])
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
