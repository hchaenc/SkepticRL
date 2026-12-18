"""Collect Full 238 first decisions. No simulation, training, or teacher labels on GPU."""

import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from ..agents import risk_calls, sft_service
from ..agents.risk_pairs import _AB
from ..benchmark.store import digest, encode
from ..models import hf_behavior
from . import grpo_continuous, grpo_preflight, probe_reference
from .corpus import _digests
from .dialogue import json_line
from .qwen_tokens import TOKENIZER_DIR, load_tokenizer

# The private request stream preserves message and schema field order.
REQUESTS = "68bf7e3c512589519e2fc23756926f7363f80df865ea1c7d540169009d66bf1d"
COUNT = 5136
GENERATE = 4089
CHUNK = 16
BUNDLE = Path("artifacts/3d3")


def reference(bundle):
    plan = json.loads((bundle / "plan.json").read_bytes())
    sft_service._check_plan(plan)
    ref = probe_reference.validate_reference_plan(
        json.loads((bundle / "reference.json").read_bytes()), plan
    )
    if (
        digest(encode(plan)) != grpo_preflight.MODEL_PLAN
        or ref["sha256"] != grpo_preflight.REFERENCE_SHA256
    ):
        raise ValueError("Expected original Full 238 plan and HF reference")
    adapter = bundle / "train/full/step-000238/adapter"
    hashes = _digests(adapter, sft_service.FILES)
    if any(hashes[name] != plan["full"][field] for name, field in sft_service.FILES.items()):
        raise ValueError("Full adapter checksum mismatch")
    return ref, adapter


def _gate(ref, scores):
    report = grpo_preflight._compare(ref["probes"], scores)
    if not report["passed"]:
        raise ValueError(f"Full identity or numerical check failed: {report}")
    return report


def _session(bundle):
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import Qwen3ForCausalLM

    runtime = hf_behavior._runtime()
    ref, adapter = reference(bundle)
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    base = grpo_preflight._load_pinned_base(Qwen3ForCausalLM, HF_HUB_CACHE, torch.bfloat16)
    model = hf_behavior._attach(base.to("cuda:0"), "full", adapter)
    session = SimpleNamespace(model=model, tokenizer=tokenizer, arm="full")
    scores = {p["name"]: probe_reference._score(model, p) for p in ref["probes"]}
    gate = _gate(ref, scores)
    print("FULL PREFLIGHT PASS", runtime, "RMSE", gate["rmse"]["full"], flush=True)
    return hf_behavior._Backend(session, "full", 0, 1.0), runtime, scores


def _inputs(path):
    raw = path.read_bytes()
    if digest(raw) != REQUESTS:
        raise ValueError("Unexpected first-decision request stream")
    lines = raw.splitlines(keepends=True)
    if len(lines) != COUNT:
        raise ValueError("Incomplete decision stream")
    return lines


def _measure(backend, wire):
    request = json.loads(wire)
    messages, tools = request["messages"], request["tools"]
    point = SimpleNamespace(messages=messages, tools=tools)
    tokenizer = backend.session.tokenizer
    prefix = risk_calls.chat_ids(point, tokenizer)
    candidates = risk_calls.probes(point, tokenizer, prefix=prefix)
    tokens = None
    if request["generate"]:
        reply = backend.generate(messages, tools, max_tokens=_AB.max_tokens, seed=_AB.seed)
        if reply.prompt_tokens != len(prefix) or prefix != hf_behavior.prompt_ids(
            tokenizer, messages, tools
        ):
            raise ValueError("Different greedy and scoring prefixes")
        tokens = backend.last_raw["token_ids"]
    scores = grpo_continuous._score(backend.session.model, candidates)
    grpo_continuous._stats(scores)
    return {"request_sha256": digest(wire), "scores": scores, "tokens": tokens}


def _write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _check_chunk(raw, lines):
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != len(lines):
        raise ValueError("Incomplete decision chunk")
    for row, wire in zip(rows, lines, strict=True):
        if (
            set(row) != {"request_sha256", "scores", "tokens"}
            or row["request_sha256"] != digest(wire)
            or (row["tokens"] is not None) != json.loads(wire)["generate"]
        ):
            raise ValueError("Wrong decision binding or greedy coverage")
        grpo_continuous._stats(row["scores"])
    return rows


def _paths(root):
    for start in range(0, COUNT, CHUNK):
        yield start, root / f"{start:05d}.jsonl"


def _seal(root, lines):
    proof = json.loads((root / "preflight.json").read_bytes())
    hashes, records = [], []
    for start, path in _paths(root):
        data = path.read_bytes()
        records.extend(_check_chunk(data, lines[start : start + CHUNK]))
        hashes.append(digest(data))
    if len(records) != COUNT or sum(r["tokens"] is not None for r in records) != GENERATE:
        raise ValueError("Unexpected decision coverage")
    return {
        "schema": "full-first-decision-v1",
        "requests_sha256": REQUESTS,
        "preflight_sha256": digest(encode(proof)),
        "chunks_sha256": digest(encode(hashes)),
    }, records


def verify(root, lines, ref):
    expected = {path.name for _, path in _paths(root)}
    if {path.name for path in root.glob("*.jsonl")} != expected:
        raise ValueError("Incomplete or unexpected chunks")
    seal, records = _seal(root, lines)
    if json.loads((root / "complete.json").read_bytes()) != seal:
        raise ValueError("Decision archive changed")
    proof = json.loads((root / "preflight.json").read_bytes())
    runtime = proof["runtime"]
    if (
        set(runtime) != {*hf_behavior.STACK, "uuid", "gpu"}
        or any(runtime.get(key) != value for key, value in hf_behavior.STACK.items())
        or not runtime.get("gpu")
        or not runtime.get("uuid", "").startswith("GPU-")
        or proof["requests_sha256"] != REQUESTS
    ):
        raise ValueError("Unexpected HF runtime or prompts")
    return records, _gate(ref, proof["scores"]), runtime


def _collect(root, lines, backend, runtime, scores):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    proof = root / "preflight.json"
    if proof.exists():
        previous = json.loads(proof.read_bytes())
        if previous["runtime"] != runtime or previous["requests_sha256"] != REQUESTS:
            raise ValueError("Resume requires the original GPU, environment and request stream")
    elif any(root.iterdir()):
        raise ValueError("Cannot resume without the original preflight")
    else:
        _write(proof, encode({"runtime": runtime, "scores": scores, "requests_sha256": REQUESTS}))
    start_time = monotonic()
    for start, path in _paths(root):
        chunk = lines[start : start + CHUNK]
        if path.exists():
            _check_chunk(path.read_bytes(), chunk)
            continue
        raw = b"".join(json_line(_measure(backend, wire)) for wire in chunk)
        _check_chunk(raw, chunk)
        _write(path, raw)
        print(
            f"Full {start + len(chunk)}/{COUNT} · elapsed {monotonic() - start_time:.0f}s",
            flush=True,
        )
    seal, _ = _seal(root, lines)
    _write(root / "complete.json", encode(seal))


def _smoke(backend, lines):
    # Measure a public spread of prefix lengths, with no use of labels or model outputs.
    total = 0.0
    _measure(backend, lines[0])  # Exclude first-call warm-up from the projection.
    for subset, count in ((lines[:GENERATE], GENERATE), (lines[GENERATE:], COUNT - GENERATE)):
        elapsed = []
        for i in range(8):
            wire = subset[len(subset) * i // 8]
            start = monotonic()
            row = _measure(backend, wire)
            elapsed.append(monotonic() - start)
            _check_chunk(json_line(row), [wire])
        total += sum(elapsed) * count / 8 / 3600
        print(
            f"Smoke · 8/{count} · projected {sum(elapsed) * count / 8 / 3600:.2f} GPU hours",
            flush=True,
        )

    print(f"Projected total ~{total:.2f} GPU hours · small sample, excludes setup", flush=True)


def run(path, root, *, smoke):
    import torch

    lines = _inputs(path)
    with torch.inference_mode():
        backend, runtime, scores = _session(BUNDLE)
        if smoke:
            _smoke(backend, lines)
        else:
            ref, _ = reference(BUNDLE)
            if (root / "complete.json").exists():
                verify(root, lines, ref)
                return
            _collect(root, lines, backend, runtime, scores)
            verify(root, lines, ref)
