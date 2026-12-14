"""Run a separate, replayable page-size experiment on the ten Pilot triplets."""

import json
import os
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random

from ..benchmark.pagination import BILLING, PAGE_SIZES, page_env
from ..benchmark.store import digest, encode, load_split, prepare, split_path
from ..checks import check_triplet
from ..evaluation.pagination import page_metrics, page_report, primary_progress
from ..models.base import BackendError
from ..scenario import PAGE_SIZE
from .audit import _verified_row
from .batch import _episode, _parallel, _read, _save, _settings, pilot_cases
from .prompts import initial_messages
from .study import BASE_URL, REVISION, study_runs


def add_pagination_command(commands):
    p = commands.add_parser(
        "pagination", help="Test primary page sizes on fixed Dev Pilot triplets"
    )
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--backend", choices=("mock", "vllm"), default="mock")
    p.add_argument("--base-url", default=BASE_URL, help="Deployed vLLM URL including /v1")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--resamples", type=int, default=1000, help="Triplet bootstrap draws or 0 to skip"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writes or HTTP"
    )
    mode.add_argument("--replay", action="store_true", help="Require all checkpoints, never infer")


def _prepare_matrix(root, cfg, replay):
    if not replay and not split_path(root, "dev", small=False).exists():
        prepare(root, "dev")
    manifest, records = load_split(root, "dev")
    cases = [c for c in pilot_cases(records) if c["track"] == "paired"]
    if len(cases) != 30 or len({c["group_id"] for c in cases}) != 10:
        raise ValueError("Expected the ten frozen Pilot triplets")
    groups = defaultdict(list)
    jobs, fingerprints = [], []
    for case in cases:
        for billing in BILLING:
            for size in PAGE_SIZES:
                env = page_env(case, size, billing)
                public = initial_messages(env.reset(), cfg.prompt, guidance=cfg.guidance)
                fingerprints.append(digest(encode(public)))
                groups[billing, size, case["group_id"]].append(env)
                jobs.append((case, billing, size, env))
    # Reject leakage or blocked reference paths before spending any model tokens.
    for group in groups.values():
        ordered = sorted(group, key=lambda e: e._world.fault)
        check_triplet(tuple(ordered))
        if any("error" in step["observation"] for env in group for step in env.trace):
            raise ValueError("Blocked pagination reference path")
    settings = {
        **_settings(cfg, manifest, cases),
        "profile": "pilot-pagination-v1",
        "prompt": cfg.prompt,
        "billing": BILLING,
        "primary_page_sizes": PAGE_SIZES,
        "replica_page_size": PAGE_SIZE,
        "budget_increment": 1,
        "initial_messages_sha256": digest(encode(fingerprints)),
    }
    # Interleave sizes and prices so a service change cannot line up with an arm boundary.
    Random(cfg.seed).shuffle(jobs)
    return settings, jobs


def pagination_command(args):
    if args.resamples < 0 or args.resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    cfg = replace(
        study_runs("pilot", args.backend)["AB"],
        workers=args.workers,
        base_url=args.base_url,
        revision=REVISION if args.backend == "vllm" else "unspecified",
    )
    out = args.root / "comparisons" / cfg.backend / "pagination"
    print(
        f"{cfg.backend} · 30 Pilot tasks × {len(PAGE_SIZES)} sizes × {len(BILLING)} billing rules "
        f"= {30 * len(PAGE_SIZES) * len(BILLING)} episodes · Standard AB · thinking off"
    )
    if cfg.backend == "vllm":
        print(f"{cfg.model} · required server revision {cfg.revision}")
    if args.dry_run:
        return
    settings, jobs = _prepare_matrix(args.root, cfg, args.replay)
    print(f"Verified {len(jobs)} reference episodes across all cells.", flush=True)
    config = out / "config.json"
    if args.replay or config.exists():
        saved = json.loads(config.read_bytes())
        if args.replay:
            settings["endpoint_sha256"] = saved.get("endpoint_sha256")
        if encode(saved) != encode(settings):
            raise ValueError("Pagination configuration changed. Use a separate --root")
    else:
        out.mkdir(parents=True, exist_ok=True)
        _save(config, encode(settings) + b"\n")
    config_hash = digest(encode(settings))
    arms = defaultdict(list)
    pending = []
    for case, billing, size, env in jobs:
        path = out / "checkpoints" / f"{billing}-{size}" / f"{case['task_id']}.json"
        key = digest(encode([config_hash, billing, size]))
        if path.exists():
            row = _checked(path, key, case, cfg.prompt, env)
            arms[billing, size].append(row)
        elif args.replay:
            raise ValueError(f"Missing pagination checkpoint {path}. Resume the run first")
        else:
            pending.append((case, billing, size, env, path, key))

    if pending:
        token = os.environ.get("SKEPTICRL_API_KEY") if cfg.backend == "vllm" else None
        client = cfg.client(cfg.prompt, token)

        def execute(case, billing, size, env, path, key):
            try:
                item = _episode(case, cfg.prompt, cfg, client, env=env)
            except BackendError as exc:
                raise BackendError(
                    f"{exc}. Stopped at {billing}/{size}/{case['task_id']}. Rerun to resume"
                ) from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            _save(path, encode({"item": item, "sha256": digest(encode([key, item]))}) + b"\n")

        def progress(done, total):
            if done == 1 or done == total or done % 15 == 0:
                print(f"Pagination · {done}/{total} new episodes", file=sys.stderr, flush=True)

        _parallel(pending, cfg.workers, execute, progress)
        for case, billing, size, env, path, key in pending:
            arms[billing, size].append(_checked(path, key, case, cfg.prompt, env))

    result = {
        "backend": cfg.backend,
        "config_sha256": config_hash,
        "episodes": len(jobs),
        **page_metrics(arms, resamples=args.resamples, seed=cfg.seed),
    }
    _save(out / "metrics.json", encode(result) + b"\n")
    _save(out / "report.md", page_report(result).encode())
    print(f"Replayed all {len(jobs)} episodes. Saved {out / 'report.md'}")


def _checked(path, key, case, prompt, env):
    item = _read(path, key, case, prompt)
    try:
        saved = item["trace"]
        row = _verified_row(case, prompt, item["row"], saved, env=env)
        row.update(primary_progress(saved["trace"]))
        row["actions_sha256"] = digest(encode([step["action"] for step in saved["trace"]]))
        return row
    except (KeyError, TypeError, AttributeError, IndexError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid pagination replay at {path}") from exc
