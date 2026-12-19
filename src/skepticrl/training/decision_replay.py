"""Local replay of the frozen parent and both continuations, with private labels."""

import json
from dataclasses import dataclass
from pathlib import Path

from ..agents.batch import _save
from ..benchmark.store import digest, encode
from . import decision_collection as collection
from . import decision_data, decision_dev, decision_gpu, decision_inputs, decision_session
from .decision_plan import ARMS
from .decision_stats import summarize
from .freeze import DEFAULT_OUT
from .qwen_tokens import TOKENIZER_DIR, load_tokenizer

# Original Full 238 first-decision chunks and scores, in addition to the Dev seal.
PARENT_SEAL = "fdd8d38c3f8f6e622ab446d58827fad047167037e8908be49ffac7fbf0d0a40f"


@dataclass(frozen=True)
class Sources:
    training: Path  # results containing continuation/, including states for offline checks
    full_dev: Path
    full_requests: Path
    full_results: Path


@dataclass(frozen=True)
class Replay:
    requests: bytes
    decisions: dict
    revisited: set[str]
    parent_episodes: list
    validation: dict


def _original(sources):
    ref, _ = decision_gpu.reference(decision_gpu.BUNDLE)
    records, _, _ = decision_gpu.verify(
        sources.full_results, decision_gpu._inputs(sources.full_requests), ref
    )
    seal = json.loads((sources.full_results / "complete.json").read_bytes())
    if digest(encode(seal)) != PARENT_SEAL:
        raise ValueError("Expected the archived Full 238 first-decision run")
    return records


def _revisited(data, rows, frozen):
    records = json.loads((DEFAULT_OUT / "split.json").read_bytes())["records"]
    index = {r["task_id"]: i for i, r in enumerate(records)}
    train = {index[r["task_id"]] for r in rows if r["split"] == "train"}
    if len(index) != len(records) or train != set(data.positions):
        raise ValueError("First-decision cohort differs from the original SFT examples")
    seen = {i for g in data.groups for i in g["indices"]} & train
    low = {index[r["task_id"]] for r in rows if r["split"] == "train" and r["risk"] == 0.01}
    for name, group in (("revisited", low & seen), ("not_revisited", low - seen)):
        expected = frozen["coverage"]["one_percent_train"][name]
        if (
            len(group) != expected["n"]
            or digest(encode(sorted(group))) != expected["indices_sha256"]
        ):
            raise ValueError("Low-risk continuation membership changed")
    return {records[i]["task_id"] for i in seen}


def _decisions(sources, candidates):
    """One reconstruction pass. Re-execute each new action in its own post-scan state."""
    wires = []
    rows = {arm: [] for arm in candidates}

    def visit(meta, prompt, tokenizer, env):
        # Only the parent diagnostic included risk-edited Train and validation histories.
        if not meta["natural"] and meta["split"] != "dev":
            return
        wire = decision_inputs._wire(prompt, True)
        for arm, replies in candidates.items():
            record = replies[len(wires)]
            if record["request_sha256"] != digest(wire):
                raise ValueError("Continuation used a different first-decision prefix")
            outcome = decision_inputs._receipt(record["tokens"], prompt, tokenizer, env)
            rows[arm].append({**meta, "outcome": outcome, "scores": record["scores"]})
        wires.append(wire)
        if len(wires) % 250 == 0 or len(wires) in (collection.SFT, collection.N):
            print(f"Replayed {len(wires)}/{collection.N} first decisions per model", flush=True)

    if candidates and (
        set(candidates) != set(ARMS) or any(len(v) != collection.N for v in candidates.values())
    ):
        raise ValueError("Expected all decisions from both continuations")
    plan, full = decision_inputs.review(sources.full_dev, records=_original(sources), visit=visit)
    audit = decision_data._audit_record()
    if plan != audit["plan"] or summarize(full) != audit["summary"]:
        raise ValueError("Full replay differs from the frozen audit")
    rows["full"] = [r for r in full if r["natural"] or r["split"] == "dev"]
    raw = b"".join(wires)
    if len(wires) != collection.N or digest(raw) != collection.REQUESTS:
        raise ValueError("Unexpected continuation decision stream")
    return raw, rows


def _parent_episodes(archive, spec, cases, tokenizer):
    # decision_inputs.review already verified the ordered combined episode and risk digest.
    key, _ = decision_dev._runtime(archive, spec)
    return [
        collection.episode(archive / "full", key, i, c, tokenizer)[0]["row"]
        for i, c in enumerate(cases)
    ]


def replay(sources, *, candidates=None):
    """Used by both CPU preparation and the independent final CPU review."""
    from . import decision_trainer

    frozen, data = decision_data.load()
    decision_session.handoff(sources.training / "continuation")
    summaries = decision_trainer.check(sources.training, frozen, data)
    print("Both step-48 checkpoints verified. Replaying the Full 238 reference.", flush=True)
    wires, rows = _decisions(sources, {} if candidates is None else candidates)
    revisited = _revisited(data, rows["full"], frozen)
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    spec, cases = collection.panel(tokenizer)
    episodes = _parent_episodes(sources.full_dev, spec, cases, tokenizer)
    validation = {
        arm: {k: v for k, v in summary["validation"].items() if k.startswith("val_loss_")}
        for arm, summary in summaries.items()
    }
    return Replay(wires, rows, revisited, episodes, validation)


def prepare(sources, requests):
    result = replay(sources)
    raw = result.requests
    if requests.exists() and requests.read_bytes() != raw:
        raise ValueError("Refusing to replace a different request stream")
    requests.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _save(requests, raw)
    return {
        **collection.plan(),
        "revisited": len(result.revisited),
        "parent_episodes": len(result.parent_episodes),
    }


def check(sources, requests, out):
    from ..evaluation import decision_report

    spec, (candidates, episodes, seal, runtime, probe) = collection.verify(
        out, requests, sources.training / "continuation"
    )
    result = replay(sources, candidates=candidates)
    episodes["full"] = result.parent_episodes
    report = {
        "schema": collection.SCHEMA,
        "plan": collection.plan(),
        "collection_sha256": seal,
        "runtime": {k: v for k, v in runtime.items() if k != "uuid"},
        "full_probe": probe,
        "validation": result.validation,
        "reference_sha256": PARENT_SEAL,
        "dev_reference_sha256": decision_dev._DEV_SEAL,
        "handoff": decision_session.handoff(sources.training / "continuation"),
        **decision_report.summarize(spec["cohorts"], result.decisions, result.revisited, episodes),
    }
    text = decision_report.markdown(report)
    _save(out / "report.json", encode(report))
    _save(out / "report.md", text.encode())
    return report["admission"]
