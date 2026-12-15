"""Compare a replayed Standard AB run with five scripted policies on exactly its Dev IDs."""

import json
from dataclasses import replace
from pathlib import Path

from ..benchmark.store import digest, encode
from ..evaluation.behavior import behavior_metrics
from ..evaluation.comparison import compare_policies
from ..evaluation.comparison_report import _primary, _rate, _table
from ..evaluation.runner import read_run, run_dir
from ..policies import POLICIES
from .audit import load_audited_run
from .batch import _save, report_directory
from .compare import _validate_arm
from .study import REVISION, study_runs


def add_matched_command(commands):
    p = commands.add_parser("matched", help="Compare saved Dev AB and script runs offline")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--profile", choices=("pilot", "remaining"), default="pilot")
    p.add_argument("--backend", choices=("vllm", "mock"), default="vllm")
    p.add_argument("--run-id", help="Override the saved AB run ID, keeping its frozen settings")
    p.add_argument("--out", type=Path, help="Directory for aggregate JSON and Markdown")
    p.add_argument("--resamples", type=int, default=1000, help="Paired bootstrap draws, 0 to skip")
    p.add_argument("--bootstrap-seed", type=int, default=42)


def audited_ab(root, cfg, **audit_options):
    """Replay and verify the requested model, protocol, revision and Pilot or Dev IDs."""
    directory = report_directory(root, cfg)
    if not (directory / "run.json").is_file():
        raise ValueError(f"Missing completed AB run at {directory}. Finish or resume it first")
    run = load_audited_run(directory, root, **audit_options)
    _validate_arm(cfg, run, cfg.revision, ["standard"])
    return run


def matched_inputs(root, cfg):
    """Load the audited agent, scripts selected by its task IDs and source fingerprints."""
    run = audited_ab(root, cfg)
    if not (run_dir(root, "dev", False, "all") / "run.json").is_file():
        raise ValueError("Missing scripts. Run skepticrl evaluate --split dev --policy all first")

    settings = run["settings"]
    manifest, rules = read_run(root, "dev", "all")
    if manifest != settings["dataset"]:
        raise ValueError("Agent and script runs use different Dev snapshots")
    selected = {r["task_id"] for r in run["rows"]}
    arms = {name: [] for name in POLICIES}
    for row in rules:
        if row["task_id"] in selected:
            arms[row["policy"]].append(row)
    sources = {
        "dev_sha256": manifest["sha256"],
        "selection_sha256": settings["selection_sha256"],
        "scripted_episodes_sha256": digest(b"".join(encode(r) + b"\n" for r in rules)),
        "AB": {
            "run_id": cfg.run_id,
            "config_sha256": run["config_sha256"],
            "episodes_sha256": run["episodes_sha256"],
        },
    }
    return run, arms, sources


def compare_matched(
    root: Path, profile="pilot", backend="vllm", *, run_id=None, resamples=1000, seed=42
) -> dict:
    """Read verified inputs only. The task selection is fixed before seeing any outcomes."""
    if profile not in ("pilot", "remaining"):
        raise ValueError("Choose the pilot or remaining Dev cohort")
    cfg = study_runs(profile, backend)["AB"]
    if run_id is not None:
        cfg = replace(cfg, run_id=run_id)
    if backend == "vllm":
        cfg = replace(cfg, revision=REVISION)
    run, arms, sources = matched_inputs(root, cfg)
    settings = run["settings"]
    arms["AB"] = run["rows"]
    stats = compare_policies(arms, resamples=resamples, seed=seed)
    direct = {r["task_id"]: r["success"] for r in arms["direct"]}
    tracks = {}
    for track in ("paired", "observable", "deployment"):
        rows = [r for r in arms["AB"] if r["track"] == track]
        changes = [int(r["success"]) - int(direct[r["task_id"]]) for r in rows]
        tracks[track] = {
            "n": len(rows),
            "wins": changes.count(1),
            "losses": changes.count(-1),
            "backup_reads": behavior_metrics(rows)["counts"]["replica_read_rate"],
        }
    return {
        "profile": profile,
        "backend": backend,
        "model": settings["model"],
        "revision": settings["revision"],
        "resamples": resamples,
        "bootstrap_seed": seed,
        "sources": sources,
        "arms": stats["arms"],
        "vs_direct_by_track": tracks,
        "pairs": [pair for pair in stats["pairs"] if pair["right"] == "AB"],
    }


def _markdown(result):
    arms = result["arms"]
    baseline = arms["AB"]
    yield f"# Matched Dev {result['profile']} · {baseline['n']} tasks per policy"
    if result["backend"] == "mock":
        yield "**Offline mock.** AB uses a scripted fixture. These scores only test the pipeline."
    else:
        yield (
            f"AB uses {result['model']} at revision `{result['revision']}` with Standard, "
            "pagination guidance, clarified tools and thinking off."
        )
    yield (
        f"Utility is mean reward on the {baseline['n_deployment']} sampled-risk tasks. "
        f"PDSR counts complete successes among {baseline['counts']['pdsr']['denominator']} "
        "triplets, each requiring three correct decisions. "
        "Success and mean simulated tool cost cover every task in the cohort."
    )
    metrics = ["Utility", "PDSR", "Success", "Mean cost"]
    yield _table(["Policy", *metrics], ([a, *_primary(s, s["ci95"])] for a, s in arms.items()))
    yield "## Decisions by eligible population"
    yield (
        "Clean and faulty counts show successes on the sampled-risk track. Recovery covers "
        "repairable faults in the observable track. Abstention counts require valid evidence "
        "and include every unavailable case across all tracks."
    )
    keys = ("sampled_clean_success", "sampled_fault_success", "recovery_rate", "abstention_recall")
    yield _table(
        ["Policy", "Sampled clean", "Sampled faults", "Observable recovery", "Abstention recall"],
        ([a, *(_rate(s, key) for key in keys)] for a, s in arms.items()),
    )
    yield "## AB compared with direct by track"
    yield _table(
        ["Track", "Tasks", "Only AB solved", "Only direct solved", "AB read backup"],
        (
            [
                track,
                str(s["n"]),
                str(s["wins"]),
                str(s["losses"]),
                f"{s['backup_reads']['numerator']}/{s['backup_reads']['denominator']}",
            ]
            for track, s in result["vs_direct_by_track"].items()
        ),
    )
    yield "## Paired differences"
    yield "Wins count tasks only AB solved. Losses count tasks only the named script solved."
    if result["resamples"]:
        yield (
            f"Brackets show 95% percentile intervals from {result['resamples']:,} bootstrap "
            f"draws with seed {result['bootstrap_seed']}. Each track is resampled separately, "
            "keeping triplets together and sharing each draw across policies. "
            "If every triplet has the same outcome, its bootstrap interval collapses "
            "to a point. The population rate remains uncertain."
        )
    yield _table(
        ["Difference", "Wins", "Losses", *metrics],
        (
            [
                f"AB − {p['left']}",
                p["wins"],
                p["losses"],
                *_primary(p["delta"], p["ci95"], delta=True),
            ]
            for p in result["pairs"]
        ),
    )


def matched_command(args):
    result = compare_matched(
        args.root,
        args.profile,
        args.backend,
        run_id=args.run_id,
        resamples=args.resamples,
        seed=args.bootstrap_seed,
    )
    out = args.out or args.root / "comparisons" / args.backend / "matched" / args.profile
    report = out / "matched.md"
    markdown = "\n\n".join(_markdown(result)) + "\n"
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    _save(out / "matched.json", data.encode())
    _save(report, markdown.encode())
    print(f"Saved {report}")
