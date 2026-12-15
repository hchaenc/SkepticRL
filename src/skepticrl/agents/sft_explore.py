"""Separate, resumable eight-rollout Dev diagnostic for the two SFT checkpoints."""

import gzip
import json
import os
import sys
import zlib
from collections import Counter
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from time import perf_counter, time

from ..benchmark.store import digest, encode, load_split, open_case, prepare, split_path
from ..evaluation.agent_report import _format_metrics
from ..evaluation.exploration import ROLLOUTS, exploration_metrics, pilot_criteria
from ..evaluation.exploration_report import exploration_markdown
from ..evaluation.weighted import weighted_decision, weighted_protocol
from ..training.grpo_protocol import GRPO
from .audit import _verified_row
from .batch import RunConfig, _episode, _parallel, _save, _settings, selected_cases
from .exploration_smoke import SMOKE_STUDY, compare_smoke, study_markdown, timed_seal
from .sft_eval import checked_configs, evaluation_plan

_SEED_DOMAIN = "sft-exploration-v1"  # Keep pre-registered seeds across archive versions.
_REVISION = "exploration-v2"
_TRAINED = ("full", "selective")


def add_explore_command(commands):
    p = commands.add_parser("sft-explore", help="Audit eight Standard AB rollouts per Dev task")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--out", type=Path, help="Aggregate JSON and Markdown directory")
    p.add_argument("--backend", choices=("mock", "vllm"), default="mock")
    p.add_argument("--profile", choices=("smoke", "remaining"), default="smoke")
    p.add_argument(
        "--arm",
        choices=(*_TRAINED, "both", "base", "all", "base-deployment", "matched"),
        help="Default both LoRAs. On remaining Dev, matched adds only the 450 Base deployment tasks.",
    )
    p.add_argument(
        "--smoke-study",
        action="store_true",
        help="Compare workers 1/4 and temperatures 0.7/1.0 on all three models",
    )
    p.add_argument(
        "--gpu-log",
        type=Path,
        help="Offline smoke study only. Import sampled device memory from the GPU host",
    )
    p.add_argument(
        "--hourly-usd", type=float, help="Optional combined hourly price for smoke projections"
    )
    p.add_argument("--proof", type=Path, help="Runtime adapter check from sft-probe")
    p.add_argument(
        "--checkpoints", type=Path, help="Local train directory with both final adapters"
    )
    p.add_argument("--launch", type=Path, help="3D.1 verified vLLM launch record")
    p.add_argument("--base-url", help="Explicit vLLM endpoint, only for collection")
    p.add_argument("--workers", type=int, help="Concurrent tasks per model (vLLM 4, mock 1)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Count rollouts offline before inference")
    mode.add_argument(
        "--collect", action="store_true", help="Fill missing slots and audit all eight"
    )


def _seeds(case, seed):
    # Match the two models and all siblings without sending any private ledger seed.
    unit = case["group_id"] or case["task_id"]
    result = [
        int(digest(encode([_SEED_DOMAIN, seed, unit, i]))[:8], 16) % (2**31)
        for i in range(ROLLOUTS)
    ]
    if len(set(result)) != ROLLOUTS:
        raise ValueError("Sampling seed collision within a task")
    return result


def _design(cases, cfg: RunConfig, temperature=GRPO.temperature):
    mock = cfg.backend == "mock"
    return {
        "schema": _REVISION,
        "grpo_sampling": asdict(GRPO),
        "grpo_sampling_sha256": GRPO.sha256,
        "profile": cfg.profile,
        "backend": cfg.backend,
        "tasks": len(cases),
        "tasks_by_track": dict(Counter(c["track"] for c in cases)),
        "selection_sha256": digest(encode([c["task_id"] for c in cases])),
        "rollouts_per_task": ROLLOUTS,
        "rollouts_per_arm": len(cases) * ROLLOUTS,
        "prompt": cfg.prompt,
        "guidance": cfg.guidance,
        "tool_version": cfg.tool_version,
        "enable_thinking": None if mock else cfg.enable_thinking,
        "temperature": None if mock else temperature,
        "top_p": None if mock else GRPO.top_p,
        "fixture": "alternating direct and verify" if mock else None,
        "seed": cfg.seed,
        "seed_schedule_sha256": digest(encode([_seeds(c, cfg.seed) for c in cases])),
        "max_tokens": cfg.max_tokens,
        "format_retries": cfg.format_retries,
    }


def _configs(args):
    if args.smoke_study:
        if (
            args.profile != "smoke"
            or args.backend != "vllm"
            or args.arm
            or args.workers is not None
        ):
            raise ValueError("--smoke-study requires vllm smoke and fixes its own arms and workers")
        if args.gpu_log and (args.plan or args.collect):
            raise ValueError("--gpu-log is only for offline smoke study replay")
        if args.hourly_usd is not None and (not isfinite(args.hourly_usd) or args.hourly_usd <= 0):
            raise ValueError("--hourly-usd must be finite and positive")
    elif args.gpu_log or args.hourly_usd is not None:
        raise ValueError("GPU log and cost projections require --smoke-study")
    if args.arm in ("base-deployment", "matched") and args.profile != "remaining":
        raise ValueError("Base deployment subset requires --profile remaining")
    if args.workers is not None and args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.base_url is not None and not (args.collect and args.backend == "vllm"):
        raise ValueError("Only vLLM --collect accepts --base-url")
    if args.backend == "mock":
        if args.arm or args.launch or args.checkpoints or args.proof:
            raise ValueError("The scripted fixture cannot represent an adapter or model arm")
        cfgs, _ = evaluation_plan("mock")
        configs = {"fixture": cfgs["base"]}
    else:
        if args.collect and not args.base_url:
            raise ValueError("vLLM collection requires an explicit --base-url")
        if args.smoke_study or args.arm in ("all", "matched"):
            arms = ("base", *_TRAINED)
        elif args.arm in (None, "both"):
            arms = _TRAINED
        else:
            arms = ("base" if args.arm == "base-deployment" else args.arm,)
        if args.plan and not args.checkpoints and not args.launch and not args.proof:
            # Sizing before training finishes. No model identity is asserted.
            cfgs, _ = evaluation_plan("vllm")
            configs = dict.fromkeys(arms, cfgs["base"])
        else:
            if not (args.checkpoints and args.launch):
                raise ValueError("vLLM exploration requires both --checkpoints and --launch")
            cfgs, _ = evaluation_plan("vllm", args.checkpoints, args.launch)
            if not args.plan or args.proof:
                cfgs = checked_configs(cfgs, args.proof, args.base_url)
            configs = {arm: cfgs[arm] for arm in arms}
    return {
        arm: replace(
            cfg,
            profile=args.profile,
            workers=args.workers or (4 if args.backend == "vllm" else 1),
            base_url=args.base_url or cfg.base_url,
        )
        for arm, cfg in configs.items()
    }


def _bind(directory, settings, collect):
    config = directory / "config.json"
    if config.exists():
        raw = config.read_bytes()
        if not collect:
            # The original tunnel need not exist for offline replay.
            saved = json.loads(raw)
            if not isinstance(saved, dict):
                raise ValueError("Invalid exploration settings")
            if settings["backend"] == "vllm":
                workers = saved.get("collection_workers")
                if type(workers) is not int or workers < 1:
                    raise ValueError("Invalid collection worker count")
                settings["collection_workers"] = workers
                settings["endpoint_sha256"] = saved.get("endpoint_sha256")
        if raw != encode(settings) + b"\n":
            raise ValueError("Exploration settings changed; refusing to mix rollouts")
    elif collect:
        directory.mkdir(parents=True, exist_ok=True)
        _save(config, encode(settings) + b"\n")
    else:
        raise ValueError("No saved exploration run. Use --collect first")
    return digest(encode(settings))


def _slot(path, key, case, index, seed, env, generate):
    """Bind a single sample to its model, task, rollout index and request seed."""
    identity = {"config_sha256": key, "task_id": case["task_id"], "rollout": index, "seed": seed}
    new = not path.exists()
    if new:
        if generate is None:
            raise ValueError(f"Missing exploration checkpoint {path.name}")
        item = generate()
    else:
        try:
            raw = gzip.decompress(path.read_bytes())
            item = json.loads(raw)["item"]
        except (EOFError, OSError, zlib.error, ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(f"Invalid exploration checkpoint {path.name}") from None

    data = {**identity, "item": item}
    checksum = digest(encode(data))
    canonical = encode({**data, "sha256": checksum})
    if not new and raw != canonical:
        raise ValueError(f"Invalid exploration checkpoint {path.name}")

    try:
        row = _verified_row(
            case, "standard", item["row"], item["trace"], env=env, include_skills=True
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"Exploration replay failed for {path.name}") from exc
    if new:
        _save(path, gzip.compress(canonical, compresslevel=3, mtime=0))
    calls = [e["action"] for e in env.trace if e["action"]["name"] != "format_error"]
    return {**row, "rollout": index, "arguments_sha256": digest(encode(calls))}, checksum


def _assessment(arm, cfg, metrics):
    if cfg.backend != "vllm" or cfg.profile != "remaining" or arm not in _TRAINED:
        return {
            **metrics,
            "minimum_met": None,
            "feasibility_met": None,
            "feasibility": {
                key: {**rule, "met": None} for key, rule in metrics.get("feasibility", {}).items()
            },
            "status": "diagnostic_only",
        }
    if not metrics["minimum_met"]:
        status = "blocked"
    elif metrics.get("feasibility_met"):
        status = "ready_for_grpo_pilot"
    else:
        status = "review_required"
    return {**metrics, "status": status}


def _run_arm(root, arm, cfg, manifest, cases, design, *, collect, experiment):
    directory = root / "exploration" / cfg.backend / cfg.profile / f"v2-{cfg.run_id}-{experiment}"
    study = experiment in SMOKE_STUDY
    slots = directory / "checkpoints"
    complete = directory / "complete.json"
    settings = _settings(cfg, manifest, cases)
    GRPO.check(cfg, settings)
    settings.update(design, arm=arm, experiment=experiment)
    if cfg.backend == "vllm":
        settings["collection_workers"] = cfg.workers
    key = _bind(directory, settings, collect)
    sealed = complete.exists()
    if collect and not sealed:
        slots.mkdir(exist_ok=True)
    elif not sealed:
        raise ValueError("Incomplete exploration run. Resume with --collect")

    paths = {f"{case['task_id']}-{i}.json.gz" for case in cases for i in range(ROLLOUTS)}
    actual = {p.name for p in slots.glob("*.json.gz")}
    if actual - paths or (sealed and actual != paths):
        raise ValueError("Unexpected or missing exploration checkpoints")

    clients = []
    if collect and not sealed:
        if cfg.backend == "mock":
            # Alternate scripted policies by slot without changing the Standard system message.
            clients = [cfg.client(prompt, None) for prompt in ("standard", "verify")]
        else:
            clients = [
                cfg.client(
                    cfg.prompt,
                    os.environ.get("SKEPTICRL_API_KEY"),
                    temperature=design["temperature"],
                    top_p=design["top_p"],
                )
            ]

    groups = [None] * len(cases)

    def execute(position, case):
        env = open_case(case)
        group = []
        for i, seed in enumerate(_seeds(case, cfg.seed)):
            path = slots / f"{case['task_id']}-{i}.json.gz"

            def generate(i=i, seed=seed):
                return _episode(
                    case, cfg.prompt, cfg, clients[i % len(clients)], env=env, sampling_seed=seed
                )

            group.append(_slot(path, key, case, i, seed, env, generate if clients else None))
        groups[position] = group

    def progress(done, total):
        if done in (1, total) or done % 25 == 0:
            print(f"{arm} verified {done}/{total} tasks × {ROLLOUTS}", file=sys.stderr, flush=True)

    timing = None
    began, clock = time(), perf_counter()
    try:
        _parallel(list(enumerate(cases)), cfg.workers, execute, progress)
    finally:
        if study and clients:
            timing = {
                "start": began,
                "elapsed": perf_counter() - clock,
                "resumed": bool(actual) or (directory / "attempt.json").exists(),
                **clients[0].request_stats(),
            }
            _save(directory / "attempt.json", encode(timing) + b"\n")
    rows, hashes = zip(*(sample for group in groups for sample in group), strict=True)
    result = exploration_metrics(rows)
    seal = {"config_sha256": key, "matrix_sha256": digest(encode(hashes)), "n": len(rows)}
    if study:
        seal, timing = timed_seal(seal, complete, timing)
    raw = encode(seal) + b"\n"
    if sealed:
        if complete.read_bytes() != raw:
            raise ValueError("Completed exploration matrix changed")
    else:
        _save(complete, raw)

    return {
        **_assessment(arm, cfg, result),
        **({"timing": timing} if study else {}),
        "source": {
            **seal,
            "model": settings["model"],
            "selection_sha256": design["selection_sha256"],
            "seed_schedule_sha256": design["seed_schedule_sha256"],
            "proof_sha256": cfg.sft_proof_sha256,
            "revision": cfg.revision,
            "collection_workers": settings.get("collection_workers"),
            "launch_sha256": cfg.sft_launch["sha256"] if cfg.sft_launch else None,
        },
        "format": _format_metrics(rows),
        "usage": {
            k: sum(r[k] for r in rows)
            for k in ("prompt_tokens", "completion_tokens", "calls", "truncations")
        },
    }


def _matrix(args, configs, cases, temperature):
    deployment = [case for case in cases if case["track"] == "deployment"]
    subset = args.arm in ("matched", "base-deployment")
    cohorts = {arm: deployment if subset and arm == "base" else cases for arm in configs}
    cfg = next(iter(configs.values()))
    design = _design(cases if args.arm != "base-deployment" else deployment, cfg, temperature)
    counts = {name: len(items) for name, items in cohorts.items()}
    totals = {name: n * ROLLOUTS for name, n in counts.items()}
    if len(set(totals.values())) > 1:
        design.pop("rollouts_per_arm")
    design.update(
        weighted_fallback=weighted_protocol(),
        weighted_fallback_sha256=digest(encode(weighted_protocol())),
        pilot_criteria=pilot_criteria(),
        pilot_criteria_sha256=digest(encode(pilot_criteria())),
        tasks_per_arm=counts,
        rollouts_by_arm=totals,
        rollouts_total=sum(totals.values()),
        workers=cfg.workers if cfg.backend == "vllm" else None,
        deployment_sha256=digest(encode([c["task_id"] for c in deployment])),
        deployment_seeds_sha256=digest(encode([_seeds(c, cfg.seed) for c in deployment])),
        launch_sha256=cfg.sft_launch["sha256"] if cfg.sft_launch else None,
    )
    return design, cohorts


def _publish(out, result, markdown, stem):
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    _save(out / f"{stem}.json", data.encode())
    _save(out / f"{stem}.md", markdown.encode())
    print(f"Saved {out / f'{stem}.md'}")


def explore_command(args):
    configs = _configs(args)
    small = args.profile == "smoke"
    if (args.collect or args.plan) and not split_path(args.root, "dev", small).exists():
        prepare(args.root, "dev", small=small)
    manifest, cases = load_split(args.root, "dev", small=small)
    cases = selected_cases(args.profile, cases)
    cfg = next(iter(configs.values()))
    if args.plan:
        design, _ = _matrix(args, configs, cases, GRPO.temperature)
        if args.smoke_study:
            design["study"] = SMOKE_STUDY
            for key in ("rollouts_per_arm", "rollouts_by_arm", "workers", "temperature"):
                design.pop(key)
            design["rollouts_total"] *= len(SMOKE_STUDY)
        print(json.dumps({**design, "arms": list(configs)}, indent=2))
        return

    launch_id = cfg.sft_launch["launch_id"] if cfg.sft_launch else "scripted"
    folder = (
        "smoke-study"
        if args.smoke_study
        else (args.arm if args.arm in ("matched", "base-deployment") else "-".join(configs))
    )
    out = args.out or (
        args.root / "comparisons" / args.backend / "sft-explore" / args.profile / launch_id / folder
    )
    cells = (
        SMOKE_STUDY
        if args.smoke_study
        else {"primary": {"workers": cfg.workers, "temperature": GRPO.temperature}}
    )
    runs = {}
    for cell, params in cells.items():
        current = {
            arm: replace(config, workers=params["workers"]) for arm, config in configs.items()
        }
        design, cohorts = _matrix(args, current, cases, params["temperature"])
        arms = {}
        for arm, config in current.items():
            chosen = cohorts[arm]
            experiment = (
                "deployment"
                if arm == "base" and args.arm in ("matched", "base-deployment")
                else cell
            )
            arms[arm] = _run_arm(
                args.root,
                arm,
                config,
                manifest,
                chosen,
                _design(chosen, config, params["temperature"]),
                collect=args.collect,
                experiment=experiment,
            )
            print(f"{cell} {arm} {arms[arm]['status']}")
        if args.backend == "vllm":
            workers = {a["source"]["collection_workers"] for a in arms.values()}
            if len(workers) != 1:
                raise ValueError("Matched arms require identical collection workers")
            design["workers"] = workers.pop()
        result = {
            "design": design,
            "arms": arms,
            "weighted_fallback": weighted_decision(design, arms),
        }
        runs[cell] = result
        _publish(
            out / cell if args.smoke_study else out,
            result,
            exploration_markdown(result),
            "exploration",
        )
    if args.smoke_study:
        study = compare_smoke(runs, args.hourly_usd, args.gpu_log)
        _publish(out, study, study_markdown(study), "smoke-study")
