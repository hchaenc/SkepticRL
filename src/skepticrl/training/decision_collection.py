"""Week 4D.3. Collect deterministic HF outputs or verify them without a GPU."""

import json
from pathlib import Path
from time import monotonic

from ..agents import compact, compact_risk
from ..agents.behavior_study import _bind
from ..benchmark.store import digest, encode
from ..models.hf_behavior import decode_completion, prompt_ids
from . import decision_data, decision_gpu, decision_plan, decision_session
from .dialogue import json_line
from .qwen_tokens import TOKENIZER_DIR, load_tokenizer

# Original SFT decisions only, followed by all three Dev levels in compact order.
REQUESTS = "36bfd1ff4038bcc19032602265689e44a68976021cd6278f812e149b8233e269"
COMPACT = "a87382a8c5054321b82803b790d2ca6badd6fea8cd942092e5b36b2aab246394"
SFT = 1291 + 67
N = SFT + 349 * 3
CHUNK = 16
SCHEMA = "decision-sft-evaluation-v1"


def inputs(path):
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    if digest(raw) != REQUESTS or len(lines) != N:
        raise ValueError("Wrong 4D.3 requests or ordering")
    return lines


def panel(tokenizer):
    spec, cases, risk = compact._inputs(Path("artifacts/bench"), "dev")
    if spec["sha256"] != COMPACT or len(cases) != 200 or len(risk) != 349:
        raise ValueError("Expected the frozen Dev comparison")
    compact_risk.verify_risk_prompts(risk, tokenizer=tokenizer)
    return spec, cases


def plan():
    frozen = decision_data.public_plan()
    return {
        "schema": SCHEMA,
        "plan_sha256": decision_plan.PLAN_SHA256,
        "arms": list(decision_plan.ARMS),
        "checkpoint": decision_plan.UPDATES,
        "requests_sha256": REQUESTS,
        "compact_sha256": COMPACT,
        "levels": frozen["evaluation"]["levels"],
        "per_arm": {"train": 1291, "validation": 67, "risk": 1047, "episodes": 200},
    }


def _chunk(wires, backend, tokenizer, previous):
    if previous is None:
        previous = [decision_gpu._measure(backend, wire) for wire in wires]
    # Use the same four complete-name scores and generated-token contract as Full.
    rows = decision_gpu._check_chunk(b"".join(map(json_line, previous)), wires)
    for row, wire in zip(rows, wires, strict=True):
        request = json.loads(wire)
        prefix = prompt_ids(tokenizer, request["messages"], request["tools"])
        decode_completion(tokenizer, row["tokens"], len(prefix), compact.AB.max_tokens)
    return rows


def episode(folder, key, index, case, tokenizer, backend=None):
    """Regrade each episode from raw token IDs, also for the original Full tape."""
    return compact._slot(
        folder / f"{index:04d}.json.gz",
        [key, folder.name, case["task_id"], None],
        backend is not None,
        lambda saved: compact._dev_row(case, backend, tokenizer, saved),
    )


def _arm(folder, key, wires, cases, tokenizer, backend):
    collect = backend is not None
    if collect:
        folder.mkdir(mode=0o700, exist_ok=True)
    starts = range(0, len(wires), CHUNK)
    expected = {f"d-{i:04d}.json.gz" for i in starts}
    expected.update(f"{i:04d}.json.gz" for i in range(len(cases)))
    found = {p.name for p in folder.glob("*.json.gz")}
    if found - expected or (not collect and found != expected):
        raise ValueError(f"Incomplete or unexpected slots for {folder.name}")
    decisions, episodes, hashes = [], [], []
    start_time = monotonic()
    for i in starts:
        chunk = wires[i : i + CHUNK]
        rows, sha = compact._slot(
            folder / f"d-{i:04d}.json.gz",
            [key, folder.name, "decision", i],
            collect,
            lambda saved, lines=chunk: _chunk(lines, backend, tokenizer, saved),
        )
        decisions.extend(rows)
        hashes.append(sha)
        if collect:
            print(
                f"{folder.name} decisions {len(decisions)}/{len(wires)} "
                f"· elapsed {monotonic() - start_time:.0f}s",
                flush=True,
            )
    for i, case in enumerate(cases):
        record, sha = episode(folder, key, i, case, tokenizer, backend)
        episodes.append(record["row"])
        hashes.append(sha)
        if collect and ((i + 1) % 10 == 0 or i + 1 == len(cases)):
            print(
                f"{folder.name} episodes {i + 1}/{len(cases)} "
                f"· elapsed {monotonic() - start_time:.0f}s",
                flush=True,
            )
    return decisions, episodes, digest(encode(hashes))


def _study(out, wires, cases, tokenizer, handoff, *, session=None):
    """Bind every slot to the pair, runtime, original Full probes and arm."""
    collect = session is not None
    start, seal = out / "experiment.json", out / "complete.json"
    if collect:
        out.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not start.exists() and any(out.iterdir()):
            raise ValueError("Use an empty directory for a new comparison")
        if seal.exists():
            raise ValueError("Collection is sealed. Use check for offline verification.")
        proof = session.proof
    else:
        if not seal.is_file():
            raise ValueError("Missing full comparison seal. Resume collection first.")
        proof = json.loads(start.read_bytes())["proof"]
    probe = decision_session.check_proof(proof)
    if encode(proof["handoff"]) != encode(handoff):
        raise ValueError("Collection used different continuation adapters")
    key = _bind(start, {"plan": plan(), "proof": proof}, create=collect)
    decisions, episodes, hashes = {}, {}, {}
    for arm in decision_plan.ARMS:
        backend = session.backend(arm) if collect else None
        decisions[arm], episodes[arm], hashes[arm] = _arm(
            out / arm, key, wires, cases, tokenizer, backend
        )
    seal_sha = _bind(seal, {"experiment_sha256": key, "arms": hashes}, create=collect)
    return decisions, episodes, seal_sha, proof["runtime"], probe


def verify(out, requests, continuation):
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    spec, cases = panel(tokenizer)
    handoff = decision_session.handoff(continuation)
    return spec, _study(out, inputs(requests), cases, tokenizer, handoff)


def _smoke(session, wires, cases):
    decision_session.check_proof(session.proof)
    sample = compact._smoke(cases)
    selected = [wires[i] for i in (0, SFT // 2, SFT - 1, SFT, SFT + 1, SFT + 2)]
    for arm in decision_plan.ARMS:
        backend = session.backend(arm)
        begin = monotonic()
        _chunk(selected, backend, session.tokenizer, None)
        split = monotonic()
        print(f"{arm} smoke · {len(selected)} decisions in {split - begin:.1f}s", flush=True)
        for case in sample:
            data = compact._dev_row(case, backend, session.tokenizer, None)
            replay = compact._dev_row(case, None, session.tokenizer, data)
            if encode(data) != encode(replay):
                raise ValueError("Smoke episode failed token replay")
        print(f"{arm} smoke · {len(sample)} episodes in {monotonic() - split:.1f}s", flush=True)
    print("SMOKE OK · no Dev verdict or checkpoint selection")


def run(out, requests, continuation, *, smoke):
    import torch

    wires = inputs(requests)
    handoff = decision_session.handoff(continuation)
    _, cases = panel(load_tokenizer(TOKENIZER_DIR))
    if not smoke and (out / "complete.json").exists():
        raise ValueError("Collection is sealed. Use check for offline verification.")
    with torch.inference_mode():
        session = decision_session.Session(continuation)
        if smoke:
            return _smoke(session, wires, cases)
        _study(out, wires, cases, session.tokenizer, handoff, session=session)
    print("COLLECTION COMPLETE · replay both arms locally before interpreting results")
