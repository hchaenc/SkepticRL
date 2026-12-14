"""Run the original prompt study, Dev extension or the larger-model Pilot."""

import os
import sys
from dataclasses import replace
from pathlib import Path

from ..models.base import BackendError
from .batch import RunConfig, evaluate_agents, report_directory
from .cli import preflight
from .prompts import PROMPTS
from .protocol import REFERENCE_MODEL

REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
REFERENCE_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
REFERENCE_URL = "http://127.0.0.1:8002/v1"
BASE_URL = "http://127.0.0.1:8001/v1"
_BACKENDS = ("mock", "vllm")
_ARMS = {
    "A": ("qwen-2c-pages", "pagination", "baseline"),
    "B": ("qwen-2c-tools", "baseline", "clarified"),
    "AB": ("qwen-2c-ab", "pagination", "clarified"),
}
_STAGES = {"smoke": ("AB",), "pilot": ("A", "B", "AB"), "remaining": ("AB",)}
_COUNTS = {"smoke": 22 * len(PROMPTS), "pilot": 100, "remaining": 800}


def study_runs(profile: str, backend: str) -> dict[str, RunConfig]:
    if profile not in _STAGES or backend not in _BACKENDS:
        raise ValueError("The study requires a known Dev profile and a mock or vllm backend")
    runs = {}
    for arm in _STAGES[profile]:
        run_id, guidance, tool_version = _ARMS[arm]
        runs[arm] = RunConfig(
            backend=backend,
            profile=profile,
            prompt="all" if profile == "smoke" else "standard",
            run_id="qwen-2e-ab" if profile == "remaining" else run_id,
            guidance=guidance,
            tool_version=tool_version,
            enable_thinking=False,
            traces=True,
        )
    return runs


def add_reference_model(parser):
    parser.add_argument(
        "--model",
        choices=(RunConfig.model, REFERENCE_MODEL),
        default=RunConfig.model,
        help="Frozen Pilot model. 4B and 32B use independent outputs and tunnel ports.",
    )


def reference_config(backend: str, model: str) -> RunConfig:
    """Use the same Pilot AB protocol for both scales, including during offline audit."""
    cfg = study_runs("pilot", backend)["AB"]
    if model == REFERENCE_MODEL:
        run_id, url, revision = "qwen-2e-32b-ab", REFERENCE_URL, REFERENCE_REVISION
    elif model == RunConfig.model:
        run_id, url, revision = cfg.run_id, BASE_URL, REVISION
    else:
        raise ValueError(f"Unknown reference model {model}")
    return replace(
        cfg,
        model=model,
        run_id=run_id,
        base_url=url,
        revision=revision if backend == "vllm" else cfg.revision,
    )


def reference_directory(root: Path, cfg: RunConfig) -> Path:
    base = root / "comparisons" / cfg.backend
    return base / "qwen3-32b" if cfg.model == REFERENCE_MODEL else base


def study_directories(root: Path, profile: str, backend: str) -> dict[str, Path]:
    """Resolve study reports without generating fixtures or contacting a model."""
    return {k: report_directory(root, cfg) for k, cfg in study_runs(profile, backend).items()}


def add_study_command(commands):
    p = commands.add_parser("agent-study", help="Run Dev studies or the 32B reference Pilot")
    p.add_argument(
        "--stage",
        choices=("all", *_STAGES, "reference"),
        default="all",
        help="all keeps the original 4B study. Choose reference for only the 100-task 32B Pilot.",
    )
    p.add_argument("--backend", choices=_BACKENDS, default="mock", help="Offline mock by default")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument(
        "--base-url", help="vLLM URL including /v1 (local port 8001 for 4B, 8002 for 32B)"
    )
    p.add_argument("--revision", help="Deployed revision (reference and remaining are pinned)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resamples", type=int, default=1000, help="Bootstrap draws or 0 to skip")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Only try a non-Dev pagination fixture for reference",
    )
    mode.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writing or inference"
    )


def study_command(args):
    if args.resamples < 0 or args.resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    reference = args.stage == "reference"
    if args.preflight and not reference:
        raise ValueError("--preflight requires --stage reference")
    pinned = REFERENCE_REVISION if reference else REVISION
    revision = pinned if args.revision is None else args.revision
    if args.backend == "vllm" and revision.strip() in ("", "unspecified"):
        raise ValueError("Supply the deployed model revision")
    if (reference or (args.stage == "remaining" and args.backend == "vllm")) and revision != pinned:
        raise ValueError(f"The {args.stage} study requires the frozen revision {pinned}")

    if reference:
        cfg = reference_config(args.backend, REFERENCE_MODEL)
        cfg = replace(cfg, workers=args.workers, base_url=args.base_url or cfg.base_url)
        if args.preflight:
            preflight(cfg, "pagination", os.environ.get("SKEPTICRL_API_KEY"))
            return
        plan = [(f"pilot AB ({cfg.run_id})", cfg, _COUNTS["pilot"])]
    else:
        profiles = ("smoke", "pilot") if args.stage == "all" else (args.stage,)
        plan = []
        for profile in profiles:
            for arm, cfg in study_runs(profile, args.backend).items():
                cfg = replace(
                    cfg,
                    workers=args.workers,
                    base_url=args.base_url or BASE_URL,
                    revision=revision if args.backend == "vllm" else cfg.revision,
                )
                plan.append((f"{profile} {arm} ({cfg.run_id})", cfg, _COUNTS[profile]))

    total = sum(count for _, _, count in plan)
    print(f"{args.backend} study · {total} Dev episodes · {args.workers} workers · traces on")
    if args.backend == "vllm":
        print(f"{plan[0][1].model} · revision {revision} · thinking off")
    elif reference:
        print(f"{REFERENCE_MODEL} rehearsal only · scripted mock")
    for label, cfg, count in plan:
        print(
            f"{label} · {count} episodes · prompt={cfg.prompt} "
            f"guidance={cfg.guidance} tools={cfg.tool_version}",
            flush=True,
        )
    if args.dry_run:
        if reference:
            print(f"Output directory · {report_directory(args.root, plan[0][1])}")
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
