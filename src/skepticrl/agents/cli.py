"""CLI entry points for local checks and model-backed Dev runs."""

import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from ..env import make
from ..evaluation.replay import episode_behavior
from .batch import BACKENDS, PROFILES, RunConfig, evaluate_agents
from .loop import run_agent
from .prompts import GUIDANCE, PROMPTS
from .schemas import TOOL_VERSIONS

_PREFLIGHT = {"single": ("sum", 100), "pagination": ("count", 217), "top_k": ("top_k", 100)}


def add_agent_command(commands):
    p = commands.add_parser("agent", help="Run tool-using agents on Dev with resumable results")
    p.add_argument(
        "--profile",
        choices=PROFILES,
        default="smoke",
        help="Dev smoke (22), Pilot (100), remaining outside Pilot (800), or full (900)",
    )
    p.set_defaults(
        sft_launch=None, sft_proof_sha256=None
    )  # Only sft-eval binds the verified launch record.
    p.add_argument("--backend", choices=BACKENDS, default="mock")
    p.add_argument("--prompt", choices=(*PROMPTS, "all"), default="all")
    p.add_argument(
        "--guidance",
        choices=GUIDANCE,
        default=RunConfig.guidance,
        help="System instructions, independent of the three decision strategies",
    )
    p.add_argument(
        "--tool-version",
        choices=TOOL_VERSIONS,
        default=RunConfig.tool_version,
        help="Tool descriptions and repair hints. The allowed arguments stay fixed",
    )
    p.add_argument(
        "--thinking",
        choices=("off", "on"),
        default="off",
        help="Qwen chat template setting. Only vLLM supports on",
    )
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
    p.add_argument(
        "--preflight",
        nargs="?",
        const="single",
        choices=tuple(_PREFLIGHT),
        help="Try one clean fixture without saving (default single page)",
    )
    audit = commands.add_parser("agent-audit", help="Replay saved Dev traces without inference")
    audit.add_argument("directory", type=Path, help="Report directory containing run.json")
    audit.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    audit.add_argument(
        "--json", action="store_true", help="Print machine-readable counts and rates"
    )


def _progress(done: int, total: int):
    if done in (1, total) or done % 25 == 0:
        print(f"Dev episodes {done}/{total}", file=sys.stderr, flush=True)


def preflight(cfg: RunConfig, fixture: str, key: str | None):
    prompt = "standard" if cfg.prompt == "all" else cfg.prompt
    op, visible = _PREFLIGHT[fixture]
    env = make(seed=7, fault="clean", op=op, visible=visible)
    result = run_agent(
        env,
        cfg.client(prompt, key),
        prompt,
        seed=cfg.seed,
        max_tokens=cfg.max_tokens,
        format_retries=cfg.format_retries,
        guidance=cfg.guidance,
        tool_version=cfg.tool_version,
    )
    print(
        json.dumps(
            {
                "backend": cfg.backend,
                "fixture": fixture,
                "model": cfg.model if cfg.backend != "mock" else "scripted-fixture",
                "revision": cfg.revision,
                "prompt": prompt,
                "guidance": cfg.guidance,
                "tool_version": cfg.tool_version,
                "enable_thinking": cfg.enable_thinking if cfg.backend == "vllm" else None,
                "behavior": episode_behavior(env),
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


def agent_command(args):
    args.enable_thinking = args.thinking == "on"
    cfg = RunConfig(**{f.name: getattr(args, f.name) for f in fields(RunConfig)})
    key = os.environ.get("SKEPTICRL_API_KEY")
    if args.preflight:
        preflight(cfg, args.preflight, key)
        return
    report = evaluate_agents(
        args.root, cfg, api_key=key, resamples=args.resamples, progress=_progress
    )
    print(f"Saved {report} and {report.parent / 'metrics.json'}")
