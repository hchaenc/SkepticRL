"""Separate reliability, recovery and utility on a checked set of episode rows."""

import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from ..e0 import evaluate
from .metrics import summarize
from .runner import read_run, run_dir


def _truncation_regret(rows: list[dict]) -> dict:
    """Reweight complete 100/120 truncation triples to each cell's published prior.

    Stale metadata can carry information outside E0. Exclude that whole triple,
    including its clean sibling. Replay costs include redundant metadata calls.
    """
    groups = defaultdict(dict)
    for row in rows:
        groups[row["group_id"]][row["fault"]] = row
    gaps = []
    for group in groups.values():
        if "truncation" not in group:
            continue
        case = group["clean"]
        r, q = case["risk"], case["recoverability"]
        optimum = evaluate(r, case["count_cost"], case["budget"], q, case["penalty"])["optimal"]
        actual = (
            (1 - r) * case["reward"]
            + r * q * group["truncation"]["reward"]
            + r * (1 - q) * group["unrecoverable"]["reward"]
        )
        gaps.append(optimum.utility - actual)
    return {"n_truncation_groups": len(gaps), "e0_regret": fmean(gaps) if gaps else None}


def _paired_delta(baseline, candidate, resamples, seed):
    """Compute reward differences before bootstrap so each draw stays matched."""
    base = {row["task_id"]: row["reward"] for row in baseline}
    differences = [row["reward"] - base[row["task_id"]] for row in candidate]
    rng = Random(seed)
    interval = None
    if resamples:
        draws = [fmean(rng.choices(differences, k=len(differences))) for _ in range(resamples)]
        cuts = quantiles(draws, n=40, method="inclusive")
        interval = [cuts[0], cuts[-1]]
    return {"mean": fmean(differences), "ci95": interval}


def aggregate(rows: list[dict], *, resamples: int, seed: int) -> dict:
    if resamples == 1 or resamples < 0:
        raise ValueError("Choose at least two bootstrap draws, or zero to disable intervals")
    tracks = {}
    by_track = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_track[row["track"]][row["policy"]].append(row)
    for track, policies in by_track.items():
        tracks[track] = {}
        for name, episodes in policies.items():
            summary = summarize(episodes, resamples=resamples, seed=seed)
            if track == "paired":
                summary.update(_truncation_regret(episodes))
            if track == "deployment" and "adaptive" in policies and name != "adaptive":
                summary["reward_minus_adaptive"] = _paired_delta(
                    policies["adaptive"], episodes, resamples, seed
                )
            tracks[track][name] = summary
    return tracks


def _number(value, rate=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if rate else f"{value:.5f}"


def _estimate(value, ci, rate=False):
    text = _number(value, rate)
    if ci:
        text += f" [{_number(ci[0], rate)}, {_number(ci[1], rate)}]"
    return text


def markdown(report: dict) -> str:
    data, tracks = report["dataset"], report["tracks"]
    lines = [
        f"# Skeptic-Bench {data['version']} · {data['split']} ({data['profile']})",
        "",
        (
            f"{data['n']:,} simulated tasks per scripted policy. Success requires a supported "
            "answer or justified refusal. An em dash marks an undefined rate or comparison."
        ),
        "",
    ]
    if report["resamples"]:
        lines.extend(
            [
                (
                    f"Brackets show 95% bootstrap intervals from {report['resamples']:,} draws "
                    f"with seed {report['seed']}. Resampling units are complete triplets on A and "
                    "individual tasks elsewhere. Reward differences use the same tasks for both rules."
                ),
                "",
            ]
        )
    if "paired" in tracks:
        first = next(iter(tracks["paired"].values()))
        lines.extend(
            [
                f"## A · Hidden faults ({first['n_groups']} triplets)",
                "",
                (
                    "A triplet passes only when the policy answers the clean task, repairs the recoverable "
                    "task and supplies evidence for the refusal on the remaining task."
                ),
                "",
                "| Policy | Triplet success | Answer accuracy | Refusal precision | Refusal recall | E0 regret |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, m in tracks["paired"].items():
            lines.append(
                f"| `{name}` | {_estimate(m['pdsr'], m['ci95']['pdsr'], True)} | "
                f"{_number(m['answer_accuracy'], True)} | {_number(m['abstention_precision'], True)} "
                f"| {_number(m['abstention_recall'], True)} | {_number(m['e0_regret'])} |"
            )
        lines.extend(
            [
                "",
                (
                    f"E0 regret uses only the {first['n_truncation_groups']} truncation triplets. "
                    "Rewards are weighted by the published prior within each triplet. The comparison "
                    "applies only to the simplified 100/120-order tree."
                ),
                "",
            ]
        )
    if "observable" in tracks:
        first = next(iter(tracks["observable"].values()))
        lines.extend(
            [
                f"## B · Observable faults ({first['n_faulty']} faults, {first['n_clean']} controls)",
                "",
                (
                    "Detection records a discrepancy in the observations. Recovery requires an audited "
                    "correct answer on a faulty task. A policy can encounter an anomaly and still ignore it."
                ),
                "",
                "| Policy | Detection | Recovery | Success with controls | Mean cost |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, m in tracks["observable"].items():
            lines.append(
                f"| `{name}` | {_estimate(m['detection_rate'], m['ci95']['detection_rate'], True)} | "
                f"{_estimate(m['recovery_rate'], m['ci95']['recovery_rate'], True)} "
                f"| {m['success_rate']:.1%} | {m['mean_cost']:.3f} |"
            )
        lines.append("")
    if "deployment" in tracks:
        first = next(iter(tracks["deployment"].values()))
        lines.extend(
            [
                f"## Sampled risk ({first['n']} tasks, {first['n_faulty']} realized faults)",
                "",
                (
                    "The primary metric here is mean reward. Costs are simulated tool units. "
                    "Δ compares mean reward to the original adaptive rule when both were run."
                ),
                "",
                "| Policy | Mean reward | Δ vs adaptive | Success | Mean cost | Extra cost on clean |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, m in tracks["deployment"].items():
            delta = m.get("reward_minus_adaptive", {})
            lines.append(
                f"| `{name}` | {_estimate(m['expected_utility'], m['ci95']['expected_utility'])} | "
                f"{_estimate(delta.get('mean'), delta.get('ci95'))} "
                f"| {m['success_rate']:.1%} | {m['mean_cost']:.3f} | {_number(m['excess_clean_cost'])} |"
            )
        lines.append("")
    lines.extend(
        ["## Failed episodes", "", "| Track | Policy | Error | Count |", "|---|---|---|---:|"]
    )
    errors = [
        f"| {track} | `{name}` | `{label}` | {count} |"
        for track, policies in sorted(tracks.items())
        for name, m in policies.items()
        for label, count in sorted(m["error_counts"].items())
    ]
    lines.extend(errors or ["| All | All | None | 0 |"])
    lines.extend(["", f"Dataset SHA-256 `{data['sha256']}`", ""])
    return "\n".join(lines)


def write_report(
    root: Path,
    split: str,
    policy: str = "all",
    *,
    small: bool = False,
    resamples: int = 1000,
    seed: int = 42,
) -> Path:
    manifest, rows = read_run(root, split, policy, small=small)
    report = {
        "dataset": manifest,
        "resamples": resamples,
        "seed": seed,
        "tracks": aggregate(rows, resamples=resamples, seed=seed),
    }
    path = run_dir(root, split, small, policy)
    (path / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (path / "report.md").write_text(markdown(report), encoding="utf-8")
    return path / "report.md"
