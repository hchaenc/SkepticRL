"""Greedy HF Dev comparison and three-level intervention, independent of vLLM."""

import gzip
import json
import subprocess
from pathlib import Path

from ..benchmark.store import digest, encode, load_split, open_case
from ..evaluation.compact_report import add_slices, markdown
from ..evaluation.skills import skill_flags
from ..models import hf_behavior
from ..models.mock import MockBackend
from ..training.grpo_protocol import GRPO
from ..training.qwen_tokens import TOKENIZER_DIR, TOKENIZER_FILES, load_tokenizer
from . import compact_plan, compact_risk, sft_service
from .batch import _episode, _save, _settings
from .behavior_archive import _Tape
from .behavior_study import _bind, _check_hf
from .sft_eval import _DRAWS, _SEED, _script_rows, _summarize
from .study import study_runs

# Canonical digest of the independently verified step-238 handoff. A remote
# collector needs only the two PEFT directories and plan.json, never Train data.
MODEL_PLAN = "369db2eabe365c69ce148328ec601dcd479dff6b68a4e218458c5dcbb23f44d8"
ARMS = ("base", *sft_service.ARMS)
AB = study_runs("remaining", "vllm")["AB"]  # settings only, no endpoint or client
SCHEMA = "sft-compact-v1"


def _handoff(bundle):
    plan = json.loads((bundle / "plan.json").read_bytes())
    sft_service._check_plan(plan)
    if digest(encode(plan)) != MODEL_PLAN:
        raise ValueError("Expected the original Week 3C model plan")
    sft_service._stage(plan, bundle / "train")
    return plan


def _smoke(dev):
    group = next(c["group_id"] for c in dev if c["track"] == "paired")
    # Keep a whole triplet, one observable case and two risk-sampled cases.
    sample = [c for c in dev if c["track"] == "deployment"][:2]
    sample.append(next(c for c in dev if c["track"] == "observable"))
    return [c for c in dev if c["group_id"] == group or c in sample]


def _inputs(root, profile):
    manifest, records = load_split(root, "dev", small=False)
    cohorts = compact_plan.plan_summary(records)
    dev = compact_plan.dev_cases(records)
    risk = compact_plan.risk_cases(records)
    if profile == "smoke":
        dev, risk = _smoke(dev), risk[:2]
    settings = _settings(AB, manifest, dev)
    GRPO.check(AB, settings)
    spec = {
        "schema": SCHEMA,
        "profile": profile,
        "cohorts": cohorts,
        "arms": list(ARMS),
        "model": sft_service.BASE,
        "revision": sft_service.PIN,
        "model_plan_sha256": MODEL_PLAN,
        "tokenizer": TOKENIZER_FILES,
        "runtime": hf_behavior.STACK,
        "prompt": AB.prompt,
        "temperature": 0,
        "risk_format_retries": 0,
        "levels": list(compact_plan.RISK_LEVELS),
        "risk_sha256": digest(encode([c["task_id"] for c in risk])),
        "dev_episodes_per_arm": len(dev),
        "risk_decisions_per_arm": len(risk) * len(compact_plan.RISK_LEVELS),
        "resamples": _DRAWS,
        "bootstrap_seed": _SEED,
        **{
            k: settings[k]
            for k in (
                "protocol",
                "prompts_sha256",
                "tools_sha256",
                "guidance",
                "tool_version",
                "enable_thinking",
                "seed",
                "max_tokens",
                "max_generation_tokens",
                "max_repeats",
                "max_tool_calls",
                "penalty",
                "format_retries",
                "selection_sha256",
            )
        },
    }
    return {**spec, "sha256": digest(encode(spec))}, dev, risk


def _dev_row(case, backend, tokenizer, previous, *, split="dev"):
    """Collect or grade from generated IDs. Wall time never enters replay hashes."""
    turns = [] if previous is None else previous["turns"]
    tape = _Tape(backend if previous is None else None, turns, tokenizer)
    env = open_case(case)
    row = _episode(case, AB.prompt, AB, tape, env=env, split=split, sampling_seed=AB.seed)["row"]
    if tape.cursor != len(turns):
        raise ValueError("Unexpected trailing episode turns")
    row.pop("latency_ms")
    row["skills"] = skill_flags(env.trace)
    return {"turns": turns, "row": row}


def _slot(path, binding, collect, evaluate):
    saved = None
    if path.exists():
        saved = json.loads(gzip.decompress(path.read_bytes()))
        # Episodes store objects, while the 4D decision collector stores lists.
        # Never pass a saved null through as a request to generate a new result.
        if saved["binding"] != binding or not isinstance(saved["data"], (dict, list)):
            raise ValueError(f"Incorrect compact slot binding in {path}")
    elif not collect:
        raise ValueError(f"Missing compact result {path}")
    data = evaluate(saved["data"] if saved is not None else None)
    body = {"binding": binding, "data": data}
    sha = digest(encode(body))
    raw = encode({**body, "sha256": sha})
    if saved is None:
        _save(path, gzip.compress(raw, mtime=0))
    elif encode(saved) != raw:
        raise ValueError(f"Compact result failed replay in {path}")
    return data, sha


def _run_slots(folder, cases, risk, backend, tokenizer, hf, key, *, split, slot_indices=None):
    """Share the same tape, request binding and regrading path across Dev and Test."""
    collect = backend is not None
    if collect:
        folder.mkdir(mode=0o700, exist_ok=True)
    jobs = [(case, None) for case in cases]
    jobs.extend((case, level) for case in risk for level in compact_plan.RISK_LEVELS)
    indices = range(len(jobs)) if slot_indices is None else slot_indices
    if len(indices) != len(jobs) or list(indices) != sorted(set(indices)):
        raise ValueError("Unexpected global slot order")
    expected = {f"{i:04d}.json.gz" for i in indices}
    if {p.name for p in folder.glob("*.json.gz")} - expected:
        raise ValueError(f"Unexpected compact results in {folder}")
    hashes, episodes, decisions = [], [], []
    for i, (case, level) in enumerate(jobs):

        def evaluate(previous, case=case, level=level):
            if level is None:
                return _dev_row(case, backend, tokenizer if hf else None, previous, split=split)
            if previous is None:
                return compact_risk.risk_row(case, level, backend, tokenizer=tokenizer, hf=hf)
            return compact_risk.replay_risk(case, level, previous, tokenizer=tokenizer, hf=hf)

        binding = [key, folder.name, case["task_id"], level]
        data, sha = _slot(folder / f"{indices[i]:04d}.json.gz", binding, collect, evaluate)
        hashes.append(sha)
        if level is None:
            episodes.append(data["row"])
        else:
            decisions.append(
                {k: data[k] for k in ("task_id", "failure_rate", "outcome", "checked")}
            )
        if collect and ((i + 1) % 25 == 0 or i + 1 in (len(cases), len(jobs))):
            print(f"{folder.name} {i + 1}/{len(jobs)} slots", flush=True)
    return episodes, decisions, digest(encode(hashes))


def _study(args):
    out = args.out
    if args.plan:
        if out:
            raise ValueError("Use --plan without --out")
        spec, _, _ = _inputs(args.root, args.profile or "dev")
        if args.bundle:
            _handoff(args.bundle)
            load_tokenizer(TOKENIZER_DIR)
        print(json.dumps(spec, indent=2, sort_keys=True))
        return spec
    if not out:
        raise ValueError("Specify a private --out directory")
    if args.collect and not args.profile:
        raise ValueError("Choose --profile smoke or dev for collection")
    if bool(args.bundle) != (args.collect == "hf"):
        raise ValueError("Only --collect hf requires --bundle with the step-238 handoff")
    if args.replay and args.profile:
        raise ValueError("Replay uses the saved profile")
    start = out / "experiment.json"
    seal = out / "complete.json"
    if args.replay and not seal.exists():
        raise ValueError("Missing complete.json. Resume collection first.")
    if out.exists() and not start.exists() and any(out.iterdir()):
        raise ValueError("Use an empty directory for a new run")
    saved = json.loads(start.read_bytes()) if start.exists() else {}
    mode = args.collect or saved["backend"]
    profile = args.profile or saved["profile"]
    if mode not in ("hf", "mock") or profile not in ("dev", "smoke"):
        raise ValueError("Unexpected compact profile or backend")
    spec, dev, risk = _inputs(args.root, profile)
    hf = mode == "hf"
    handoff = _handoff(args.bundle) if args.bundle else None
    experiment = {"profile": profile, "backend": mode, "plan_sha256": spec["sha256"]}
    collect = bool(args.collect and not seal.exists())
    if collect:
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
    experiment_sha = _bind(start, experiment, create=collect)
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    if profile == "dev":
        compact_risk.verify_risk_prompts(risk, tokenizer=tokenizer)
    session = None
    if hf:
        if collect:
            session = hf_behavior.HFSession(handoff, args.bundle / "train")
            meta = {
                "runtime": session.runtime,
                "shards": session.shards,
                "experiment_sha256": experiment_sha,
            }
        else:
            meta = json.loads((out / "runtime.json").read_bytes())
        _check_hf(meta, experiment_sha)
    else:
        meta = {"fixture": "scripted-v1", "experiment_sha256": experiment_sha}
    key = _bind(out / "runtime.json", meta, create=collect)
    runs, risks, hashes = {}, {}, {}
    for arm in ARMS:
        backend = None
        if collect:
            backend = (
                session.backend(arm, 0)
                if hf
                else MockBackend("verify" if arm == "full" else "standard")
            )
        runs[arm], decisions, hashes[arm] = _run_slots(
            out / arm, dev, risk, backend, tokenizer, hf, key, split="dev"
        )
        risks[arm] = compact_risk.risk_summary(decisions)
    controls = _script_rows(dev, policies=("adaptive_plus",))
    hashes["adaptive_plus"] = digest(encode(controls))
    completed = _bind(seal, {"runtime_sha256": key, "digests": hashes}, create=collect)
    rows = {**runs, **controls}
    stats = _summarize(rows, ARMS)
    for label, values in rows.items():
        add_slices(stats["arms"][label], values)
    result = {
        "backend": mode,
        "profile": profile,
        "plan": spec,
        "complete_sha256": completed,
        "gpu": meta["runtime"]["gpu"] if hf else None,
        "risk": risks,
        **stats,
    }
    text = markdown(result)
    _save(out / "report.json", encode(result))
    _save(out / "report.md", text.encode())
    print(f"{mode} {profile} · {out / 'report.md'}")
    return result


def add_compact_command(commands):
    parser = commands.add_parser("sft-compact", help="HF Dev-200 and paired three-level risk study")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Inspect the selection without inference")
    mode.add_argument("--collect", choices=("hf", "mock"))
    mode.add_argument("--replay", action="store_true", help="Offline validation and regrading")
    parser.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    parser.add_argument("--profile", choices=("smoke", "dev"))
    parser.add_argument("--bundle", type=Path, help="Directory containing plan.json and train/")
    parser.add_argument("--out", type=Path, help="Private checkpoint and report directory")


def compact_command(args):
    try:
        return _study(args)
    except (KeyError, TypeError, IndexError, AttributeError, EOFError, RecursionError) as exc:
        raise ValueError("Malformed compact evaluation artifact") from exc
    except subprocess.SubprocessError as exc:
        raise ValueError("Unable to verify physical GPU") from exc
