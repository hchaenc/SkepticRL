"""One fixed five-policy study. Smoke uses the disjoint synthetic Dev fixture."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from ..benchmark import store
from ..benchmark.store import digest, encode
from ..evaluation import final_report
from ..models import final_hf
from ..models.mock import MockBackend
from ..training import decision_gpu, grpo_preflight, probe_reference
from ..training.dialogue import json_line
from ..training.qwen_tokens import TOKENIZER_DIR, load_tokenizer
from . import compact, final_plan, risk_pairs, sft_eval
from .batch import _save
from .behavior_study import _bind, _check_hf
from .compact_plan import RISK_LEVELS

ROOT = Path("artifacts/bench")
_RUNS = {"mock": ("smoke", "mock"), "smoke": ("smoke", "hf"), "collect": ("test", "hf")}
_RULE = "adaptive_plus"


def verify(bundle, paired):
    """Check private inputs on CPU without opening any benchmark split."""
    spec = final_plan.plan()
    if final_hf.verify_bundle(bundle, paired) != spec["models"]:
        raise ValueError("Unexpected model identities")
    final_hf.verify_paired_tensors(paired)
    decision_gpu.reference(bundle)
    load_tokenizer(TOKENIZER_DIR)


def _cases(profile, root, spec):
    if profile == "smoke":
        design = store.cases("dev", small=True)
        data = store._audit(design)
        manifest = store._manifest("dev", True, design, data)
        records = [json.loads(line) for line in data.splitlines()]
    elif profile == "test":
        manifest, records = store.load_split(root, "test")
        if encode(manifest) != encode(spec["dataset"]):
            raise ValueError("Expected the published full ID Test manifest")
    else:
        raise ValueError("Invalid evaluation profile")
    ids = [r["task_id"] for r in records]
    groups = Counter(r["group_id"] for r in records if r["track"] == "paired")
    if (
        len(ids) != len(set(ids))
        or len(ids) != manifest["n"]
        or Counter(r["track"] for r in records) != manifest["tracks"]
        or len(groups) != manifest["groups"]
        or None in groups
        or set(groups.values()) != {3}
    ):
        raise ValueError("Expected distinct tasks and complete matched triplets")
    return manifest, records


def _cohort(records, tokenizer):
    """Determine eligibility without model responses. Only vary the public risk scalar."""
    excluded = Counter(dict.fromkeys(risk_pairs._EXCLUSIONS, 0))
    fingerprint = sha256()
    control = []
    for prompt, env in risk_pairs._matrix(records, excluded, tokenizer):
        if prompt.failure_rate not in RISK_LEVELS:
            continue
        fingerprint.update(json_line(vars(prompt)))
        outcome = risk_pairs._control(prompt.messages, env)
        control.append(
            {
                "task_id": prompt.task_id,
                "failure_rate": prompt.failure_rate,
                "outcome": outcome,
                "checked": outcome != "compute",
            }
        )
    selected = {row["task_id"] for row in control}
    sampled = [r for r in records if r["track"] == "deployment"]
    eligible = [r for r in sampled if r["task_id"] in selected]
    order = [(r["task_id"], p) for r in eligible for p in RISK_LEVELS]
    if (
        not eligible
        or len(eligible) + sum(excluded.values()) != len(sampled)
        or [(r["task_id"], r["failure_rate"]) for r in control] != order
    ):
        raise ValueError("Incomplete or misaligned risk histories")
    cohort = {
        "episodes": len(records),
        "selection_sha256": digest(encode([r["task_id"] for r in records])),
        "risk_histories": len(eligible),
        "risk_exclusions": dict(excluded),
        "risk_prompts_sha256": fingerprint.hexdigest(),
        "risk_decisions": len(control),
        "slots_per_model": len(records) + len(control),
    }
    return cohort, eligible, control


def _measure(model, ref):
    import torch

    with torch.inference_mode():
        return {p["name"]: probe_reference._score(model, p) for p in ref["probes"]}


def _probe(path, key, session, ref):
    """Gate every live Full load, and retain the original gate for portable CPU replay."""
    if session is not None:
        scores = _measure(session.model, ref)
        result = decision_gpu._gate(ref, scores)
        print(f"FULL PREFLIGHT PASS · RMSE {result['rmse']['full']:.5f}", flush=True)
    if path.exists():
        saved = json.loads(path.read_bytes())
        reduced = saved["reference"]
        scores = saved["scores"]
    elif session is not None:
        reduced = {
            "runtime": ref["runtime"],
            "probes": [{k: p[k] for k in ("name", "positions", "scores")} for p in ref["probes"]],
        }
    else:
        raise ValueError("Missing Full preflight")
    if digest(encode(reduced)) != grpo_preflight._SCORE_SHA256:
        raise ValueError("Unexpected Full reference vectors")
    decision_gpu._gate(reduced, scores)
    body = {"runtime_sha256": key, "reference": reduced, "scores": scores}
    return _bind(path, body, create=session is not None)


def _mode(command, out):
    start = out / "experiment.json"
    sealed = (out / "complete.json").exists()
    if command == "check" and not sealed:
        raise ValueError("Missing complete.json. Resume collection first.")
    if (out.exists() and any(out.iterdir())) and not start.exists():
        raise ValueError("Use an empty directory for a new study")
    saved = json.loads(start.read_bytes()) if start.exists() else None
    if command == "check":
        mode = (saved["profile"], saved["backend"])
    elif command in _RUNS:
        if sealed:
            raise ValueError("Already sealed. Use check for offline replay.")
        mode = _RUNS[command]
    else:
        raise ValueError("Unknown evaluation command")
    if mode not in _RUNS.values() or (
        saved is not None and (saved["profile"], saved["backend"]) != mode
    ):
        raise ValueError("Incompatible evaluation profile or backend")
    if saved is not None:
        if saved["plan_sha256"] != final_plan.PLAN_SHA256:
            raise ValueError("Archive is bound to another evaluation plan")
        started = {p.name for p in out.iterdir() if p.is_dir()}
        if started - set(final_hf.ARMS):
            raise ValueError("Unexpected policy directory")
        if started and not (out / "runtime.json").is_file():
            raise ValueError("Missing original runtime.json")
        if mode[1] == "hf" and started - {"base"} and not (out / "full-probe.json").is_file():
            raise ValueError("Missing original Full preflight")
    return mode


def status(out):
    """Progress counts only. Individual files and the seal are verified by check."""
    experiment = json.loads((out / "experiment.json").read_bytes())
    if experiment["plan_sha256"] != final_plan.PLAN_SHA256:
        raise ValueError("Archive is bound to another evaluation plan")
    n = experiment["cohort"]["slots_per_model"]
    print(f"{experiment['profile']} · {experiment['backend']} · files on disk")
    for arm in final_hf.ARMS:
        print(f"{arm} {sum(1 for _ in (out / arm).glob('*.json.gz'))}/{n}")
    print("Seal present · use check" if (out / "complete.json").exists() else "Incomplete")


def _execute(command, out, *, root, bundle, paired):
    profile, mode = _mode(command, out)
    collect = command != "check"
    hf = mode == "hf"
    spec = final_plan.plan()
    session = ref = None
    if hf and collect:
        if not bundle or not paired:
            raise ValueError("Expected the SFT bundle and paired step-3 adapter")
        ref, _ = decision_gpu.reference(bundle)
        session = final_hf.Session(bundle, paired)
        tokenizer = session.tokenizer
    else:
        if bundle or paired:
            raise ValueError("Replay and mock require no model inputs")
        tokenizer = load_tokenizer(TOKENIZER_DIR)
    manifest, records = _cases(profile, root, spec)
    split = manifest["split"]
    cohort, eligible, control = _cohort(records, tokenizer)
    experiment = {
        "plan_sha256": final_plan.PLAN_SHA256,
        "backend": mode,
        "profile": profile,
        "dataset": manifest,
        "cohort": cohort,
    }
    experiment_sha = _bind(out / "experiment.json", experiment, create=collect)
    runtime_path = out / "runtime.json"
    if hf:
        if collect:
            meta = {
                "runtime": session.runtime,
                "shards": session.shards,
                "experiment_sha256": experiment_sha,
            }
        else:
            meta = json.loads(runtime_path.read_bytes())
        _check_hf(meta, experiment_sha)
    else:
        meta = {"fixture": "scripted-v1", "experiment_sha256": experiment_sha}
    key = _bind(runtime_path, meta, create=collect)
    episodes, decisions, hashes = {}, {}, {}
    probe = None
    for arm in final_hf.ARMS:
        backend = None
        if collect:
            backend = (
                session.backend(arm)
                if hf
                else MockBackend("verify" if arm in ("full", final_hf.PAIRED) else "standard")
            )
        if hf and arm == "full":
            probe = _probe(out / "full-probe.json", key, session, ref)
        episodes[arm], decisions[arm], hashes[arm] = compact._run_slots(
            out / arm, records, eligible, backend, tokenizer, hf, key, split=split
        )
    episodes.update(sft_eval._script_rows(records, policies=(_RULE,), split=split))
    decisions[_RULE] = control
    hashes[_RULE] = digest(encode([episodes[_RULE], control]))
    order = [(r["task_id"], level) for r in eligible for level in RISK_LEVELS]
    roster = [(r["task_id"], split) for r in records]
    for name in spec["arms"]:
        if [(row["task_id"], row["split"]) for row in episodes[name]] != roster or [
            (row["task_id"], row["failure_rate"]) for row in decisions[name]
        ] != order:
            raise ValueError(f"Unexpected episode or risk roster for {name}")
    seal = {"runtime_sha256": key, "full_probe_sha256": probe, "digests": hashes}
    completed = _bind(out / "complete.json", seal, create=collect)
    if command == "collect":
        # No provisional Test tables. Publication requires a complete independent replay.
        return {"complete_sha256": completed}
    result = {
        **experiment,
        "complete_sha256": completed,
        **final_report.summarize(episodes, decisions),
    }
    text = final_report.markdown(result)
    _save(out / "report.json", encode(result))
    _save(out / "report.md", text.encode())
    return result


def run(command, out, *, root=ROOT, bundle=None, paired=None):
    """One writer per private directory, including across interrupted sessions."""
    import fcntl
    import os

    if command in _RUNS:
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not out.is_dir():
        raise ValueError("Missing evaluation directory")
    descriptor = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _execute(command, out, root=root, bundle=bundle, paired=paired)
    finally:
        os.close(descriptor)
