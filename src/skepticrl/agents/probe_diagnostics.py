"""Private launch diagnostics for the HF/vLLM comparison. Never issue a Dev proof."""

import hashlib
import json
import math
import os
import re
from http.client import HTTPException
from pathlib import Path

from ..benchmark.store import digest, encode
from ..models.base import BackendError
from ..models.vllm import VLLMBackend
from ..training import probe_reference
from . import adapter_probe as probe
from . import sft_service

_ARMS = probe._ARMS
SCHEMA = "sft-probe-diagnostics-v1"


def analyze(probes, observed) -> dict:
    """Use the original 33 log probabilities and score all arms even on disagreement."""
    if (
        not isinstance(probes, list)
        or len(probes) != 16
        or sum(len(p["positions"]) for p in probes) != 33
        or probe_reference._probe_hash(probes) != probe_reference.PROBES_SHA256
    ):
        raise ValueError("Expected all frozen probe positions")
    if not isinstance(observed, dict) or set(observed) != set(_ARMS):
        raise ValueError("Expected exactly three observed arms")

    def vector(rows):
        if not isinstance(rows, dict) or set(rows) != {p["name"] for p in probes}:
            raise ValueError("Incomplete probe set")
        result = []
        for p in probes:
            values = rows[p["name"]]
            if (
                not isinstance(values, list)
                or len(values) != len(p["positions"])
                or not all(map(probe._valid, values))
            ):
                raise ValueError("Invalid probe scores")
            result.extend(values)
        return result

    if any(set(p["scores"]) != set(_ARMS) for p in probes):
        raise ValueError("Incomplete reference arms")
    refs = {a: vector({p["name"]: p["scores"][a] for p in probes}) for a in _ARMS}
    limits = probe._LIMITS
    distances = {}
    for arm in _ARMS:
        values = vector(observed[arm])
        errors = {
            a: [abs(x - y) for x, y in zip(values, ref, strict=True)] for a, ref in refs.items()
        }
        rmse = {a: math.sqrt(math.fsum(x * x for x in d) / len(d)) for a, d in errors.items()}
        other = min(v for a, v in rmse.items() if a != arm)
        own, peak = rmse[arm], max(errors[arm])
        distances[arm] = {
            "rmse": rmse,
            "max_absolute": peak,
            "identity_ok": other - own >= limits["min_gap"] and own <= other * limits["max_ratio"],
            "numerical_ok": own <= limits["rmse"] and peak <= limits["max_absolute"],
        }
    return {
        "limits": limits.copy(),
        "distances": distances,
        "identity_ok": all(d["identity_ok"] for d in distances.values()),
        "numerical_ok": all(d["numerical_ok"] for d in distances.values()),
    }


def _binding(configs, reference):
    if not isinstance(configs, dict) or set(configs) != set(_ARMS):
        raise ValueError("Expected a complete paired launch")
    launch = configs["base"].sft_launch
    if not launch:
        raise ValueError("Missing launch")
    plan, uid = launch["plan"], launch["launch_id"]
    root = Path(launch["adapter_root"])
    expected = sft_service.launch_record(plan, uid, root, launch["runtime"], launch["python"])
    models = sft_service.names(plan, uid)
    if any(
        cfg.backend != "vllm"
        or cfg.model != models[arm]
        or cfg.revision != sft_service.PIN
        or encode(cfg.sft_launch) != encode(expected)
        for arm, cfg in configs.items()
    ):
        raise ValueError("Launch, model aliases or revisions differ")
    ref = probe_reference.validate_reference_plan(reference, plan)
    hashes = {
        f"{arm}/{filename}": plan[arm][field]
        for arm in sft_service.ARMS
        for filename, field in sft_service.FILES.items()
    }
    return {
        "schema": SCHEMA,
        "launch_sha256": expected["sha256"],
        "launch_id": uid,
        "models": models,
        "staged_sha256": hashes,
        "reference_sha256": ref["sha256"],
        "request": probe._REQUEST.copy(),
    }


def _check_live(root, binding, base_url):
    """Verify every served path and alias on the host before and after scoring."""
    for folder, names in [
        (root, sft_service.ARMS),
        *((root / a, sft_service.FILES) for a in sft_service.ARMS),
    ]:
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or {p.name for p in folder.iterdir()} != set(names)
        ):
            raise ValueError("Unexpected staged adapter directory")
    for name, expected in binding["staged_sha256"].items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected staged adapter file {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Staged SHA-256 mismatch for {name}")
    models = binding["models"]
    client = VLLMBackend(
        base_url=base_url, model=models["base"], api_key=os.getenv("SKEPTICRL_API_KEY")
    )
    try:
        status, raw = client._request("GET", "/models")
        if status != 200 or sorted(m["id"] for m in json.loads(raw)["data"]) != sorted(
            models.values()
        ):
            raise ValueError
    except (OSError, HTTPException, TypeError, KeyError, ValueError, RecursionError):
        raise BackendError("Expected exactly the three verified vLLM aliases") from None


def _record(binding, reference, endpoint, observed):
    if not isinstance(endpoint, str) or not re.fullmatch("[a-f0-9]{64}", endpoint):
        raise ValueError("Invalid endpoint digest")
    body = {
        **binding,
        "endpoint_sha256": endpoint,
        "observed": observed,
        **analyze(reference["probes"], observed),
    }
    return {**body, "sha256": digest(encode(body))}


def measure_identity(configs, reference, base_url: str) -> dict:
    """Capture a diagnostic on the serving host. Callers must gate behavior on identity_ok."""
    binding = _binding(configs, reference)
    root = Path(configs["base"].sft_launch["adapter_root"])
    _check_live(root, binding, base_url)
    observed = probe._measure(configs, reference["probes"], base_url)
    _check_live(root, binding, base_url)
    return _record(binding, reference, probe._endpoint(base_url), observed)


def validate_identity(record, configs, reference, base_url: str | None = None) -> dict:
    """Check a diagnostic offline against the independently supplied launch and reference."""
    try:
        binding = _binding(configs, reference)
        endpoint = probe._endpoint(base_url) if base_url is not None else record["endpoint_sha256"]
        expected = _record(binding, reference, endpoint, record["observed"])
        if encode(record) != encode(expected):
            raise ValueError("Diagnostic differs from the launch, endpoint, scores or protocol")
        return expected
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError):
        raise ValueError("Malformed identity diagnostic") from None
