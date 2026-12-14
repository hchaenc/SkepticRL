"""CLI entry points for local checks and model-backed Dev runs."""

import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from ..env import make
from .batch import BACKENDS, PROFILES, RunConfig, evaluate_agents
from .loop import run_agent
from .prompts import PROMPTS


def add_agent_command(commands):
    p = commands.add_parser("agent", help="Run tool-using agents on Dev with resumable results")
    p.add_argument("--profile", choices=PROFILES, default="smoke", help="22, 100 or 900 Dev tasks")
    p.add_argument("--backend", choices=BACKENDS, default="mock")
    p.add_argument("--prompt", choices=(*PROMPTS, "all"), default="all")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--run-id", default="default", help="Reuse this ID to resume a run")
    p.add_argument("--model", default=RunConfig.model)
    p.add_argument("--base-url", default=RunConfig.base_url, help="Chat server URL including /v1")
    p.add_argument("--revision", default=RunConfig.revision, help="Deployed revision for tracking")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--max-tokens", type=int, default=RunConfig.max_tokens, help="Generation cap per turn"
    )
    p.add_argument("--seed", type=int, default=42, help="Sampling and bootstrap seed")
    p.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds")
    p.add_argument(
        "--format-retries",
        type=int,
        choices=(0, 1, 2),
        default=RunConfig.format_retries,
        help="Extra model responses for malformed calls per episode, shared across passes (default 2)",
    )
    p.add_argument("--retries", type=int, default=2, help="Retries per transient HTTP failure")
    p.add_argument("--resamples", type=int, default=1000, help="Bootstrap draws or 0 to skip")
    p.add_argument("--traces", action="store_true", help="Save full model turns and env receipts")
    p.add_argument("--usd-per-million", type=float, nargs=2, metavar=("INPUT", "OUTPUT"))
    p.add_argument("--preflight", action="store_true", help="Try one clean fixture without saving")


def _progress(done: int, total: int):
    if done in (1, total) or done % 25 == 0:
        print(f"Dev episodes {done}/{total}", file=sys.stderr, flush=True)


def agent_command(args):
    cfg = RunConfig(**{f.name: getattr(args, f.name) for f in fields(RunConfig)})
    key = os.environ.get("SKEPTICRL_API_KEY")
    if args.preflight:
        prompt = "standard" if cfg.prompt == "all" else cfg.prompt
        env = make(seed=7, fault="clean", op="sum", visible=100)
        result = run_agent(
            env,
            cfg.client(prompt, key),
            prompt,
            seed=cfg.seed,
            max_tokens=cfg.max_tokens,
            format_retries=cfg.format_retries,
        )
        print(
            json.dumps(
                {
                    "backend": cfg.backend,
                    "prompt": prompt,
                    "actions": [event["action"].get("name", "invalid") for event in env.trace],
                    "outcome": result["final"]["info"]["outcome"],
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "finish_reason": result["turns"][-1]["finish_reason"],
                    "format_errors": result["format_errors"],
                    "format_retries": result["format_retries"],
                    "format_recovered": result["format_recovered"],
                    "first_attempt_valid": result["first_attempt_valid"],
                    "truncations": result["truncations"],
                },
                indent=2,
            )
        )
        if result["format_errors"] and not result["format_recovered"]:
            raise ValueError("Preflight format error. Check the tool parser and generation cap")
        return
    report = evaluate_agents(
        args.root, cfg, api_key=key, resamples=args.resamples, progress=_progress
    )
    print(f"Saved {report} and {report.parent / 'metrics.json'}")
