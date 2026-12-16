"""Pre-registered HF/vLLM screen. This module cannot issue an evaluation proof."""

import json
import os
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

from ..benchmark.store import digest, encode
from ..env import make
from ..evaluation.behavior_agreement import ARMS, RULES, decision, markdown, summarize
from ..models import hf_behavior
from ..models.base import BackendError
from ..models.mock import MockBackend
from ..training import probe_reference, qwen_tokens
from ..training.grpo_protocol import GRPO
from . import adapter_probe, probe_diagnostics, sft_service
from .batch import _save, _settings
from .behavior_archive import episode
from .behavior_cases import CASES_SHA256, cases
from .sft_eval import _plan_json, evaluation_plan
from .study import study_runs

SCHEMA = "sft-behavior-v1"
PLAN_SHA256 = "7abfa2ba14a63e1fc5dbed757ca8399adfbfdee1554f4159f10fa150cc4745e6"
ENDPOINT = "http://127.0.0.1:8000/v1"


def schedule():
    jobs = []
    for case in cases():
        for draw in range(-1, GRPO.group_size if case["sampled"] else 0):
            seed = (
                42
                if draw < 0
                else int(digest(encode([SCHEMA, case["pair"], draw]))[:8], 16) % 2**31
            )
            jobs.append(
                {
                    "id": case["id"],
                    "pair": case["pair"],
                    "risk": case["risk"],
                    "mode": "greedy" if draw < 0 else "sample",
                    "draw": draw,
                    "seed": seed,
                }
            )
    return jobs


def _protocol():
    config = study_runs("remaining", "vllm")["AB"]
    settings = _settings(config, {}, [])
    GRPO.check(config, settings)
    jobs = schedule()
    return {
        "schema": SCHEMA,
        "cases_sha256": CASES_SHA256,
        "schedule_sha256": digest(encode(jobs)),
        "model": sft_service.BASE,
        "revision": sft_service.PIN,
        "arms": list(ARMS),
        "step": 238,
        "hf": hf_behavior.STACK,
        "shards": hf_behavior.SHARDS,
        "tokenizer": qwen_tokens.TOKENIZER_FILES,
        "vllm": "0.33.0",
        "workers": 1,
        "probe_limits": adapter_probe._LIMITS,
        "probes_sha256": probe_reference.PROBES_SHA256,
        **{k: settings[k] for k in ("protocol", "prompts_sha256", "tools_sha256")},
        "sampling": asdict(GRPO),
        "greedy_temperature": 0,
        "greedy_seed": 42,
        "ledgers": len({job["pair"] for job in jobs}),
        "greedy_per_arm": sum(job["mode"] == "greedy" for job in jobs),
        "sample_per_arm": sum(job["mode"] == "sample" for job in jobs),
        "episodes_per_backend": len(ARMS) * len(jobs),
        "rules": RULES,
        "decision_order": [
            "identity_required",
            "review_backend",
            "insufficient_signal",
            "deployment_only_review",
            "eligible_for_fresh_preflight",
        ],
    }


def protocol():
    spec = _protocol()
    if digest(encode(spec)) != PLAN_SHA256:
        raise ValueError("Changed behavior protocol. Version a new plan before collecting.")
    return {**spec, "sha256": PLAN_SHA256}


def _bind(path, data, *, create):
    if path.exists():
        if encode(json.loads(path.read_bytes())) != encode(data):
            raise ValueError(
                f"Conflicting {path.name}. Use the original inputs or a fresh directory."
            )
    elif create:
        _save(path, encode(data))
    else:
        raise ValueError(f"Missing {path.name}")
    return digest(encode(data))


def _run_side(root, side, meta, factory, tokenizer=None, *, before_seal=None):
    """Only fill missing episodes on this side. Replay every existing slot."""
    folder = root / side
    jobs = schedule()
    catalog = {c["id"]: c for c in cases()}
    hashes = []
    rows = {}
    seal = root / f"{side}-complete.json"
    rejected = root / f"{side}-rejected.json"
    if rejected.exists():
        raise ValueError("Failed service integrity check. Use a fresh paired directory.")
    collect = factory is not None and not seal.exists()
    if not collect and not seal.exists():
        raise ValueError(f"Missing {seal.name}. Resume collection first.")
    meta_sha = _bind(root / f"{side}.json", meta, create=collect)
    for arm in ARMS:
        subdir = folder / arm
        if collect:
            subdir.mkdir(parents=True, exist_ok=True)
        names = {f"{index:04}.json.gz" for index in range(len(jobs))}
        if {p.name for p in subdir.glob("*.json.gz")} - names:
            raise ValueError(f"Unexpected episode in {side}/{arm}")
        rows[arm] = []
        last_id = None
        for index, job in enumerate(jobs):
            if last_id != job["id"]:
                env = make(**catalog[job["id"]]["options"])
                last_id = job["id"]
            path = subdir / f"{index:04}.json.gz"
            # Construct even on resume to preserve the sequential PEFT switch order.
            backend = factory(arm, job) if collect else None
            binding = {"side": side, "arm": arm, "meta_sha256": meta_sha, **job}
            row, sha = episode(path, env, binding, backend=backend, tokenizer=tokenizer)
            rows[arm].append(row)
            hashes.append(sha)
            if (index + 1) % 24 == 0 and collect:
                print(f"{side} {arm} {index + 1}/{len(jobs)}", flush=True)
    result = {
        "meta_sha256": meta_sha,
        "episodes": len(hashes),
        "episodes_sha256": digest(encode(hashes)),
    }
    if collect and before_seal:
        try:
            before_seal()
        except (OSError, ValueError, BackendError, subprocess.SubprocessError):
            _save(rejected, encode(result))
            raise
    return rows, _bind(seal, result, create=collect)


def _check_hf(meta, experiment):
    runtime = meta["runtime"]
    if (
        meta != {"experiment_sha256": experiment, "runtime": runtime, "shards": hf_behavior.SHARDS}
        or set(runtime) != {*hf_behavior.STACK, "gpu", "uuid"}
        or any(runtime[k] != v for k, v in hf_behavior.STACK.items())
        or not runtime["gpu"]
        or not runtime["uuid"].startswith("GPU-")
    ):
        raise ValueError("HF runtime, shard or experiment mismatch")


def _check_gpu(runtime, launch):
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=15
    ).split()
    if devices != [runtime["uuid"]] or launch["runtime"]["gpu"] != runtime["gpu"]:
        raise ValueError("Use the same single GPU for HF and vLLM")


def _collect_hf(root, experiment, plan, train):
    session = hf_behavior.HFSession(plan, train)
    meta = {"experiment_sha256": experiment, "runtime": session.runtime, "shards": session.shards}
    _check_hf(meta, experiment)

    def factory(arm, job):
        return session.backend(arm, 0 if job["mode"] == "greedy" else GRPO.temperature, GRPO.top_p)

    _run_side(root, "hf", meta, factory, session.tokenizer)
    print("HF COMPLETE. Exit this process before starting the diagnostic vLLM service.")


def _identity(root, configs, reference, live, runtime):
    path = root / "identity.json"
    launch = configs["base"].sft_launch
    if runtime["gpu"] != launch["runtime"]["gpu"]:
        raise ValueError("Different GPU types in paired run")
    if live:
        _check_gpu(runtime, launch)
        if not path.exists():
            if (root / "vllm.json").exists():
                raise ValueError("Missing identity for existing vLLM job")
            record = probe_diagnostics.measure_identity(configs, reference, ENDPOINT)
            _save(path, encode(record))
    record = probe_diagnostics.validate_identity(
        json.loads(path.read_bytes()), configs, reference, ENDPOINT
    )
    if record["identity_ok"] is not True:
        raise ValueError("Identity failed. Kept identity.json and blocked behavior diagnostics.")
    if live:
        probe_diagnostics._check_live(Path(launch["adapter_root"]), record, ENDPOINT)
        print(
            f"Identity OK. Original absolute limits passed = {record['numerical_ok']}. Diagnostic only.",
            flush=True,
        )
    return record


def _clients(configs):
    clients = {}
    for arm, cfg in configs.items():
        cfg = replace(cfg, base_url=ENDPOINT)
        GRPO.check(cfg, _settings(cfg, {}, []))
        for mode, temp in (("greedy", 0), ("sample", GRPO.temperature)):
            clients[arm, mode] = cfg.client(
                GRPO.prompt, os.getenv("SKEPTICRL_API_KEY"), temperature=temp, top_p=GRPO.top_p
            )
    return lambda arm, job: clients[arm, job["mode"]]


def _fixture(arm, job):
    return MockBackend("verify" if job["draw"] % 2 else "standard")


def _pair(root, experiment, mock, live, configs, reference):
    identity = None
    if mock:
        meta = {"experiment_sha256": experiment, "fixture": "scripted-v1"}
        hf, hf_sha = _run_side(root, "hf", meta, _fixture if live else None)
        factory = _fixture if live else None
    else:
        meta = json.loads((root / "hf.json").read_bytes())
        _check_hf(meta, experiment)
        hf, hf_sha = _run_side(
            root, "hf", meta, None, qwen_tokens.load_tokenizer(qwen_tokens.TOKENIZER_DIR)
        )
        identity = _identity(root, configs, reference, live, meta["runtime"])
        factory = _clients(configs) if live else None
    online_meta = {
        "experiment_sha256": experiment,
        "hf_complete_sha256": hf_sha,
        "identity_sha256": identity["sha256"] if identity else None,
    }

    def verify_service():
        _check_gpu(meta["runtime"], configs["base"].sft_launch)
        probe_diagnostics._check_live(
            Path(configs["base"].sft_launch["adapter_root"]), identity, ENDPOINT
        )

    vllm, vllm_sha = _run_side(
        root,
        "vllm",
        online_meta,
        factory,
        before_seal=verify_service if live and not mock else None,
    )
    jobs = schedule()
    arms = {
        arm: summarize(
            [
                {**job, "hf": left, "vllm": right}
                for job, left, right in zip(jobs, hf[arm], vllm[arm], strict=True)
            ]
        )
        for arm in ARMS
    }
    numerical = identity["numerical_ok"] if identity else None
    report = {
        "schema": SCHEMA,
        "mock": mock,
        **online_meta,
        "vllm_complete_sha256": vllm_sha,
        "protocol_sha256": PLAN_SHA256,
        "identity_ok": identity["identity_ok"] if identity else None,
        "numerical_ok": numerical,
        "distances": identity["distances"] if identity else None,
        "arms": arms,
        "decision": decision(arms, mock=mock, numerical_ok=numerical),
    }
    _save(root / "report.json", encode(report))
    _save(root / "report.md", markdown(report).encode())
    print(f"{report['decision']} · {root / 'report.md'}")
    return report


def add_behavior_command(commands):
    parser = commands.add_parser("sft-behavior", help="Independent HF/vLLM diagnostic only")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--collect", choices=("mock", "hf", "vllm"))
    modes.add_argument("--replay", action="store_true", help="Offline regrade of both sides")
    parser.add_argument("--out", type=Path, help="Private paired job directory")
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--launch", type=Path)


def _command(args):
    spec = protocol()
    root = args.out
    if not args.plan and root is None:
        raise ValueError("A private --out directory is required")
    if (args.checkpoints is None) != (args.reference is None):
        raise ValueError("Supply --checkpoints and --reference together")
    if args.plan and (args.launch or root):
        raise ValueError("--plan does not take --launch or --out")
    mock = args.collect == "mock" or (args.replay and args.checkpoints is None)
    if mock and (args.checkpoints or args.launch):
        raise ValueError("Mock rehearsal cannot use trained weights or a launch")
    if not mock and not args.plan and not args.checkpoints:
        raise ValueError("Real behavior diagnostics require --checkpoints and --reference")
    if bool(args.launch) != (args.collect == "vllm" or (args.replay and not mock)):
        raise ValueError("Only real vLLM collection and real replay require --launch")

    inputs = {}
    plan = reference = configs = None
    if args.checkpoints:
        configs, adapters = evaluation_plan("vllm", args.checkpoints, args.launch)
        plan = configs["base"].sft_launch["plan"] if args.launch else _plan_json(configs, adapters)
        sft_service._check_plan(plan)
        reference = probe_reference.validate_reference_plan(
            json.loads(args.reference.read_bytes()), plan
        )
        inputs = {
            "model_plan_sha256": digest(encode(plan)),
            "reference_sha256": reference["sha256"],
        }
    if args.plan:
        print(json.dumps({**spec, **inputs}, sort_keys=True, indent=2))
        return

    start = args.collect in ("mock", "hf")
    if start:
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "experiment.json").exists() and any(root.iterdir()):
            raise ValueError("Use an empty directory to start a new paired study")
    experiment = _bind(
        root / "experiment.json",
        {"protocol_sha256": PLAN_SHA256, "mock": mock, **inputs},
        create=start,
    )
    if args.collect == "hf":
        return _collect_hf(root, experiment, plan, args.checkpoints)
    return _pair(root, experiment, mock, bool(args.collect), configs, reference)


def behavior_command(args):
    try:
        return _command(args)
    except (KeyError, TypeError, IndexError, AttributeError, EOFError, RecursionError) as exc:
        raise ValueError("Malformed paired behavior artifact") from exc
    except subprocess.SubprocessError as exc:
        raise ValueError("Unable to verify physical GPU") from exc
