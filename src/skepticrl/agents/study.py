"""Run the Week 2C.3 Dev matrix through the existing resumable agent driver."""

import os
import sys
from dataclasses import replace
from pathlib import Path

from ..models.base import BackendError
from .batch import RunConfig, evaluate_agents, report_directory
from .prompts import PROMPTS

REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
BASE_URL = "http://127.0.0.1:8001/v1"
_BACKENDS = ("mock", "vllm")
_ARMS = {
    "A": ("qwen-2c-pages", "pagination", "baseline"),
    "B": ("qwen-2c-tools", "baseline", "clarified"),
    "AB": ("qwen-2c-ab", "pagination", "clarified"),
}
_STAGES = {"smoke": ("AB",), "pilot": ("A", "B", "AB")}


def study_runs(profile: str, backend: str) -> dict[str, RunConfig]:
    if profile not in _STAGES or backend not in _BACKENDS:
        raise ValueError("The study requires smoke or pilot and a mock or vllm backend")
    runs = {}
    for arm in _STAGES[profile]:
        run_id, guidance, tool_version = _ARMS[arm]
        runs[arm] = RunConfig(
            backend=backend,
            profile=profile,
            prompt="all" if profile == "smoke" else "standard",
            run_id=run_id,
            guidance=guidance,
            tool_version=tool_version,
            enable_thinking=False,
            traces=True,
        )
    return runs


def study_directories(root: Path, profile: str, backend: str) -> dict[str, Path]:
    """Resolve study reports without generating fixtures or contacting a model."""
    return {k: report_directory(root, cfg) for k, cfg in study_runs(profile, backend).items()}


def add_study_command(commands):
    p = commands.add_parser("agent-study", help="Run the A+B Smoke and A/B/A+B Dev Pilot study")
    p.add_argument("--stage", choices=("all", *_STAGES), default="all")
    p.add_argument("--backend", choices=_BACKENDS, default="mock", help="Offline mock by default")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--base-url", default=BASE_URL, help="Deployed vLLM URL including /v1")
    p.add_argument("--revision", default=REVISION, help="Record the revision already deployed")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resamples", type=int, default=1000, help="Bootstrap draws or 0 to skip")
    p.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writing or inference"
    )


def study_command(args):
    if args.resamples < 0 or args.resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    if args.backend == "vllm" and args.revision.strip() in ("", "unspecified"):
        raise ValueError("Supply the deployed model revision")
    profiles = tuple(_STAGES) if args.stage == "all" else (args.stage,)
    plan = []
    total = 0
    for profile in profiles:
        for arm, cfg in study_runs(profile, args.backend).items():
            cfg = replace(
                cfg,
                workers=args.workers,
                base_url=args.base_url,
                revision=args.revision if args.backend == "vllm" else cfg.revision,
            )
            count = 22 * len(PROMPTS) if profile == "smoke" else 100
            plan.append((f"{profile} {arm} ({cfg.run_id})", cfg, count))
            total += count

    print(f"{args.backend} study · {total} Dev episodes · {args.workers} workers · traces on")
    if args.backend == "vllm":
        print(f"{RunConfig.model} · revision {args.revision} · thinking off")
    for label, cfg, count in plan:
        print(
            f"{label} · {count} episodes · prompt={cfg.prompt} "
            f"guidance={cfg.guidance} tools={cfg.tool_version}",
            flush=True,
        )
    if args.dry_run:
        return

    key = os.environ.get("SKEPTICRL_API_KEY") if args.backend == "vllm" else None
    for label, cfg, _ in plan:

        def progress(done, size, name=label):
            if done in (1, size) or done % 25 == 0:
                print(f"{name} · {done}/{size}", file=sys.stderr, flush=True)

        try:
            report = evaluate_agents(
                args.root, cfg, api_key=key, resamples=args.resamples, progress=progress
            )
        except (BackendError, OSError, ValueError) as exc:
            raise ValueError(f"Study stopped at {label}. {exc}") from exc
        print(f"Saved {report}", flush=True)
