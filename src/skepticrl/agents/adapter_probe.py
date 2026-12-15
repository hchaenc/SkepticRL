"""Compare a live vLLM launch with independent PEFT prompt log-probabilities."""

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
from . import sft_service
from .batch import _save

_ARMS = ("base", *sft_service.ARMS)
# All distances use natural log probabilities at fixed prompt positions. A tied
# or weakly separated reference cannot identify a served model reliably.
_LIMITS = {"rmse": 0.25, "max_absolute": 1.0, "min_gap": 0.01, "max_ratio": 0.8}
_REQUEST = {
    "stream": False,
    "prompt_logprobs": 1,
    "return_token_ids": True,
    "add_special_tokens": False,
    "max_tokens": 1,
    "temperature": 0,
}


def add_probe_command(commands):
    p = commands.add_parser("sft-probe", help="Compare live Base and both LoRAs to PEFT scores")
    p.add_argument("--checkpoints", type=Path, required=True, help="Both step-238 checkpoints")
    p.add_argument("--launch", type=Path, required=True, help="Verified 3D.1 launch record")
    p.add_argument("--reference", type=Path, required=True, help="Independent PEFT reference JSON")
    p.add_argument("--base-url", required=True, help="vLLM endpoint including /v1")
    p.add_argument("--out", type=Path, required=True, help="Private, launch-specific proof JSON")


def _endpoint(url):
    return digest(url.rstrip("/").encode())


def _valid(value):
    return type(value) in (float, int) and -100_000 < value <= 0


def _read_scores(body, model, probe):
    """vLLM 0.33.0 puts both prompt fields on the completion choice."""
    try:
        reply = json.loads(body)
        choices = reply["choices"]
        if reply["model"] != model or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        ids = probe["token_ids"]
        probs = choice["prompt_logprobs"]
        if (
            choice["finish_reason"] not in ("length", "stop")
            or encode(choice["prompt_token_ids"]) != encode(ids)
            or not isinstance(probs, list)
            or len(probs) != len(ids)
            or probs[0] is not None
        ):
            raise ValueError
        # The requested token can differ from the top-ranked prediction.
        scores = [probs[i][str(ids[i])]["logprob"] for i in probe["positions"]]
        if not all(map(_valid, scores)):
            raise ValueError
        return scores
    except (KeyError, TypeError, ValueError, IndexError, RecursionError):
        raise BackendError(
            "Invalid model, prompt tokens or prompt_logprobs in vLLM probe"
        ) from None


def _measure(configs, probes, base_url):
    observed = {}
    for arm in _ARMS:
        model = configs[arm].model
        client = VLLMBackend(
            base_url=base_url,
            model=model,
            verify_model=True,
            api_key=os.environ.get("SKEPTICRL_API_KEY"),
        )
        observed[arm] = {}
        try:
            client._check_model()
            for probe in probes:
                payload = encode({**_REQUEST, "model": model, "prompt": probe["token_ids"]})
                status, body = client._request("POST", "/completions", payload)
                if status != 200:
                    raise BackendError(f"vLLM probe returned HTTP {status}")
                observed[arm][probe["name"]] = _read_scores(body, model, probe)
        except (OSError, HTTPException, ValueError, RecursionError):
            raise BackendError(f"Could not verify {arm} against the live vLLM server") from None
    return observed


def _distances(probes, observed):
    if not isinstance(observed, dict) or set(observed) != set(_ARMS):
        raise ValueError("Probe requires all three models")
    results = {}
    for arm, samples in observed.items():
        if not isinstance(samples, dict) or set(samples) != {p["name"] for p in probes}:
            raise ValueError(f"Incomplete probe set for {arm}")
        errors = {label: [] for label in _ARMS}
        for probe in probes:
            values = samples[probe["name"]]
            if (
                not isinstance(values, list)
                or len(values) != len(probe["positions"])
                or not all(map(_valid, values))
            ):
                raise ValueError(f"Invalid probe scores for {arm}")
            for label, diffs in errors.items():
                pairs = zip(values, probe["scores"][label], strict=True)
                diffs.extend(abs(v - ref) for v, ref in pairs)
        rmse = {
            label: math.sqrt(math.fsum(d * d for d in diffs) / len(diffs))
            for label, diffs in errors.items()
        }
        own = rmse[arm]
        peak = max(errors[arm])
        other = min(v for k, v in rmse.items() if k != arm)
        if (
            own > _LIMITS["rmse"]
            or peak > _LIMITS["max_absolute"]
            or other - own < _LIMITS["min_gap"]
            or own > other * _LIMITS["max_ratio"]
        ):
            raise ValueError(
                f"Probe mismatch or ambiguous identity for {arm} "
                f"(RMSE {own:.5f}, nearest alternative {other:.5f}, max error {peak:.5f})"
            )
        results[arm] = {"rmse": rmse, "max_absolute": peak}
    return results


def _proof(configs, reference, endpoint, observed):
    launch = next(iter(configs.values())).sft_launch
    models = sft_service.names(launch["plan"], launch["launch_id"])
    if not re.fullmatch(r"[0-9a-f]{64}", endpoint) or any(
        cfg.backend != "vllm" or cfg.sft_launch != launch or models.get(arm) != cfg.model
        for arm, cfg in configs.items()
    ):
        raise ValueError("Probe requires one verified vLLM launch")
    record = {
        "schema": "sft-probe-v1",
        "launch_sha256": launch["sha256"],
        "launch_id": launch["launch_id"],
        "models": models,
        "endpoint_sha256": endpoint,
        "request": _REQUEST,
        "limits": _LIMITS,
        "reference": reference,
        "observed": observed,
        "distances": _distances(reference["probes"], observed),
    }
    return {**record, "sha256": digest(encode(record))}


def read_proof(path: Path, configs: dict, base_url: str | None = None) -> dict:
    """Revalidate the reference and recompute every distance, even for a single requested arm."""
    if not path or not configs or not next(iter(configs.values())).sft_launch:
        raise ValueError("A verified vLLM launch and an SFT probe proof are required")
    try:
        saved = json.loads(path.read_bytes())
        ref = probe_reference.validate_reference(saved["reference"], configs)
        endpoint = _endpoint(base_url) if base_url is not None else saved["endpoint_sha256"]
        expected = _proof(configs, ref, endpoint, saved["observed"])
        if encode(saved) != encode(expected):
            raise ValueError("Probe record differs from launch, endpoint, scores or protocol")
        return expected
    except (KeyError, AttributeError, TypeError, RecursionError, IndexError, OverflowError):
        raise ValueError("Malformed SFT probe proof") from None


def probe_command(args):
    from .sft_eval import evaluation_plan

    configs, _ = evaluation_plan("vllm", args.checkpoints, args.launch)
    reference = probe_reference.read_reference(args.reference, configs)
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("Choose a fresh probe proof path")
    observed = _measure(configs, reference["probes"], args.base_url)
    result = _proof(configs, reference, _endpoint(args.base_url), observed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _save(args.out, encode(result) + b"\n")
    print(json.dumps({"sha256": result["sha256"], "distances": result["distances"]}, indent=2))
