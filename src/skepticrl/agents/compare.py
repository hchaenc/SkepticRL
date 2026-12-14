"""Replay complete Dev runs before comparing the same strategies and task IDs."""

from dataclasses import replace
from pathlib import Path

from ..benchmark.store import encode
from ..evaluation.comparison import compare_prompt
from ..evaluation.comparison_report import write_comparison
from .audit import load_audited_run
from .batch import RunConfig, _settings, report_directory
from .prompts import PROMPTS
from .study import study_runs


def add_compare_command(commands):
    p = commands.add_parser("agent-compare", help="Compare audited Dev runs offline")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--out", type=Path, help="Destination for the comparison files")
    p.add_argument("--backend", choices=("mock", "vllm"), default="mock")
    p.add_argument(
        "--suite",
        choices=("history", "smoke", "pilot"),
        default="pilot",
        help="Five original Smoke runs, those five plus AB, or the three Standard Pilot runs",
    )
    p.add_argument("--resamples", type=int, default=1000, help="Paired bootstrap draws, 0 to skip")
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--freeze", choices=("A", "B", "AB"), help="Record a reviewed vLLM Pilot choice")


def _plan(suite: str, backend: str) -> dict[str, RunConfig]:
    pilot = study_runs("pilot", backend)
    if suite == "pilot":
        return pilot
    if suite not in ("history", "smoke") or backend != "vllm":
        raise ValueError("The historical Smoke comparisons require --backend vllm")
    base = RunConfig(backend=backend, run_id="qwen-v2", traces=True)
    configs = {
        "Base": base,
        "A": replace(pilot["A"], profile="smoke", prompt="all"),
        "B": replace(pilot["B"], profile="smoke", prompt="all"),
        "C": replace(base, run_id="qwen-2c-enhanced", guidance="enhanced"),
        "D": replace(base, run_id="qwen-2c-thinking", enable_thinking=True),
    }
    if suite == "smoke":
        configs.update(study_runs("smoke", backend))
    return configs


def _validate_arm(cfg, run, revision, prompts):
    """Check actual prompt and tool fingerprints, not just the directory names."""
    saved = run["settings"]
    if run["prompts"] != prompts:
        raise ValueError(f"Unexpected prompt matrix for {cfg.run_id}")
    records = [r for r in run["rows"] if r["policy"] == prompts[0]]
    expected = _settings(replace(cfg, revision=revision), saved["dataset"], records)
    # A restarted Pod may have a different SSH tunnel. Keep its hash for provenance.
    expected["endpoint_sha256"] = saved.get("endpoint_sha256")
    if cfg.run_id == "qwen-v2":
        saved = {"guidance": "baseline", "tool_version": "baseline", **saved}
    if encode(saved) != encode(expected):
        changed = sorted(
            k for k in expected.keys() | saved.keys() if expected.get(k) != saved.get(k)
        )
        raise ValueError(f"Incompatible settings for {cfg.run_id}: {', '.join(changed)}")


def compare_runs(root: Path, suite: str, backend: str, *, resamples=1000, seed=42) -> dict:
    if resamples < 0 or resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    plan = _plan(suite, backend)
    prompts = ["standard"] if suite == "pilot" else list(PROMPTS)
    directories = {k: report_directory(root, cfg) for k, cfg in plan.items()}
    for directory in directories.values():
        if not (directory / "run.json").is_file():
            raise ValueError(f"Missing completed run at {directory}. Finish or resume it first")

    sources = {}
    groups = {p: {} for p in prompts}
    revision = None
    for label, cfg in plan.items():
        run = load_audited_run(directories[label], root)
        if revision is None:
            revision = run["settings"].get("revision")
            if backend == "vllm" and (not revision or revision == "unspecified"):
                raise ValueError("Comparison requires a recorded model revision")
        _validate_arm(cfg, run, revision, prompts)
        sources[label] = {
            "run_id": cfg.run_id,
            **{k: run[k] for k in ("settings", "config_sha256", "episodes_sha256")},
        }
        for p in prompts:
            groups[p][label] = [r for r in run["rows"] if r["policy"] == p]
    results = {}
    for p, arms in groups.items():
        results[p] = compare_prompt(arms, resamples=resamples, seed=seed)
        results[p]["tasks"] = _paired_tasks(arms)
    return {
        "suite": suite,
        "backend": backend,
        "resamples": resamples,
        "bootstrap_seed": seed,
        "sources": sources,
        "prompts": results,
    }


def _paired_tasks(arms):
    tasks = {}
    for label, rows in arms.items():
        for row in rows:
            task = tasks.setdefault(
                row["task_id"],
                {
                    **{k: row[k] for k in ("task_id", "track", "group_id", "op", "fault", "risk")},
                    "arms": {},
                },
            )
            task["arms"][label] = {
                k: row[k]
                for k in (
                    "success",
                    "outcome",
                    "error",
                    "reward",
                    "cost",
                    "actions",
                )
            }
    return list(tasks.values())


def compare_command(args):
    if args.freeze and (args.suite != "pilot" or args.backend != "vllm"):
        raise ValueError("Freeze requires all three real Standard Pilot runs (--backend vllm)")
    result = compare_runs(
        args.root, args.suite, args.backend, resamples=args.resamples, seed=args.bootstrap_seed
    )
    out = args.out or args.root / "comparisons" / args.backend / args.suite
    report = write_comparison(out, result, freeze=args.freeze)
    print(f"Saved {report}")
    if args.freeze:
        print(f"Selected {args.freeze} in {out / 'frozen-config.json'}")
