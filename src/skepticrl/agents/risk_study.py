"""Matched next-decision measurements for Base, Full and Selective on a single launch."""

import json
import math
import os
import sys
from array import array
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from ..benchmark.store import digest, encode, prepare, split_path
from ..evaluation.risk_report import risk_markdown, risk_svg
from .batch import _save
from .risk_archive import run_archive
from .risk_calls import chat_ids
from .risk_protocol import ARMS, SCOPES, inputs, projection, protocol, requests
from .sft_eval import checked_configs, evaluation_plan


def add_risk_command(commands):
    p = commands.add_parser("sft-risk", help="Measure paired greedy actions and tool-name log odds")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument(
        "--out", type=Path, help="Aggregate reports only. Private checkpoints stay under --root"
    )
    p.add_argument("--backend", choices=("mock", "vllm"), default="mock")
    p.add_argument("--profile", choices=("smoke", "remaining"), default="smoke")
    p.add_argument("--scope", choices=tuple(SCOPES), default="grid", help="Auxiliary scores only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--launch", type=Path)
    p.add_argument("--proof", type=Path)
    p.add_argument("--base-url", help="Only for explicit vLLM collection")
    p.add_argument("--hourly-usd", type=float, help="Full-grid vLLM Smoke only")
    p.add_argument("--budget-usd", type=float, help="Predeclared budget for the formal risk study")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Print protocol and request counts without inference"
    )
    mode.add_argument(
        "--collect", action="store_true", help="Fill missing samples. Default is sealed replay"
    )


def _design(args):
    if args.workers < 1:
        raise ValueError("Risk study requires positive workers")
    fees = (args.hourly_usd, args.budget_usd)
    if any(v is not None for v in fees) and (
        (args.backend, args.profile, args.scope) != ("vllm", "smoke", "grid")
        or any(v is None or not math.isfinite(v) or v <= 0 for v in fees)
    ):
        raise ValueError("Set both positive USD amounts before full-grid vLLM Smoke only")
    if bool(args.base_url) != (args.collect and args.backend == "vllm"):
        raise ValueError("Supply --base-url only and always for vLLM --collect")
    if args.out and args.plan:
        raise ValueError("--plan prints to stdout. Choose --out only for collection or replay")
    spec = protocol()
    design = {
        **spec,
        "protocol_sha256": digest(encode(spec)),
        "backend": args.backend,
        "profile": args.profile,
        "scope": args.scope,
        "workers": args.workers,
        "requests": requests(args.profile, args.scope),
        "hourly_usd": args.hourly_usd,
        "budget_usd": args.budget_usd,
    }
    identity = (args.checkpoints, args.launch, args.proof)
    configs = {}
    if args.backend == "mock":
        if any(identity):
            raise ValueError("A risk fixture cannot represent a trained adapter")
        design["fixture"] = "synthetic-v1"
    elif not args.plan or any(identity):
        if not all(identity):
            raise ValueError(
                "Risk collection and replay require --checkpoints, --launch and --proof"
            )
        configs, _ = evaluation_plan("vllm", args.checkpoints, args.launch)
        configs = checked_configs(configs, args.proof, args.base_url)
        design.update(
            model_alias_sha256={arm: digest(configs[arm].model.encode()) for arm in ARMS},
            launch_sha256=configs["base"].sft_launch["sha256"],
            proof_sha256=configs["base"].sft_proof_sha256,
        )
    return design, configs


def risk_command(args):
    design, configs = _design(args)
    if args.plan:
        print(json.dumps(design, indent=2, allow_nan=False))
        return
    # The formal archive locks scope per launch. Never change the panel silently on resume.
    run = design.get("launch_sha256", "fixture-" + args.scope)
    directory = args.root / "risk-v1" / args.backend / run / args.profile
    if not args.collect and not (directory / "complete.json").is_file():
        raise ValueError(
            "No complete risk archive. Use --collect first or resume an interrupted run"
        )
    small = args.profile == "smoke"
    if args.collect and not split_path(args.root, "dev", small).exists():
        prepare(args.root, "dev", small=small)
    out = args.out or directory / "report"
    if out.resolve() == directory.resolve():
        raise ValueError("Keep aggregate output separate from private checkpoints")
    print("Checking paired histories and pinned chat tokens…", file=sys.stderr, flush=True)
    rows, tokenizer = inputs(args.root, args.profile)
    prefixes = []
    fingerprint = sha256()
    for row, _ in rows:
        ids = chat_ids(row, tokenizer)
        fingerprint.update(encode(ids))
        prefixes.append(array("I", ids))
    design["chat_ids_sha256"] = fingerprint.hexdigest()
    clients = None
    if args.collect:
        clients = (
            {
                arm: replace(cfg, base_url=args.base_url).client(
                    "standard", os.environ.get("SKEPTICRL_API_KEY")
                )
                for arm, cfg in configs.items()
            }
            if configs
            else dict.fromkeys(ARMS, "mock")
        )
    result = run_archive(directory, design, rows, prefixes, tokenizer, clients)
    if result["seconds"]:
        result["requests_per_second"] = {
            phase: design["requests"][phase] / seconds
            for phase, seconds in result["seconds"].items()
        }
        print("Requests per second", json.dumps(result["requests_per_second"]))
    if args.budget_usd:
        result["projection"] = (
            projection(result["seconds"], args.hourly_usd, args.budget_usd)
            if result["seconds"]
            else None
        )
        print("Smoke projection", json.dumps(result["projection"]))
    out.mkdir(parents=True, exist_ok=True)
    _save(out / "risk.svg", risk_svg(result).encode())
    _save(out / "risk.md", risk_markdown(result).encode())
    _save(out / "risk.json", (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(f"Verified {args.backend} {args.profile} · {out / 'risk.md'}")
