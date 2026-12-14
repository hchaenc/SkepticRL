"""Agent metrics on complete cohorts. Keep simulated costs and token prices separate."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from ..grader import Outcome
from .behavior import BEHAVIOR_LABELS, behavior_metrics
from .metrics import summarize
from .report import _estimate, _number


def _format_metrics(rows):
    """Count episodes once, even when a model needs multiple format retries."""
    n = len(rows)
    affected = [r for r in rows if r["format_errors"]]
    error_free = [r for r in rows if not r["format_errors"]]
    counts = {
        "first_attempt_validity": (sum(r["first_attempt_valid"] for r in rows), n),
        "episode_format_error_rate": (len(affected), n),
        "format_recovery_rate": (sum(r["format_recovered"] for r in affected), len(affected)),
        "terminal_format_error_rate": (sum(r["outcome"] == Outcome.FORMAT for r in rows), n),
        "conditional_decision_success": (sum(r["success"] for r in error_free), len(error_free)),
        "overall_success_rate": (sum(r["success"] for r in rows), n),
    }
    return {
        **{key: num / den if den else None for key, (num, den) in counts.items()},
        "counts": {
            key: {"numerator": num, "denominator": den} for key, (num, den) in counts.items()
        },
    }


def _usage(rows, prices):
    inputs = sum(r["prompt_tokens"] for r in rows)
    outputs = sum(r["completion_tokens"] for r in rows)
    return {
        "episodes": len(rows),
        "prompt_tokens": inputs,
        "completion_tokens": outputs,
        "mean_calls": fmean(r["calls"] for r in rows),
        "mean_latency_ms": fmean(r["latency_ms"] for r in rows),
        "second_passes": sum(r["passes"] == 2 for r in rows),
        "format_errors": sum(r["format_errors"] for r in rows),
        "format_retries": sum(r.get("format_retries", 0) for r in rows),
        "truncated": sum(
            r.get("truncations", 0) > 0 or r.get("finish_reason") == "length" for r in rows
        ),
        "estimated_usd": (inputs * prices[0] + outputs * prices[1]) / 1e6 if prices else None,
    }


_FORMAT_LABELS = {
    "first_attempt_validity": "First response valid",
    "episode_format_error_rate": "Any format error",
    "format_recovery_rate": "Format recovery among affected episodes",
    "terminal_format_error_rate": "Terminal format error",
    "conditional_decision_success": "Conditional decision success (zero format errors)",
    "overall_success_rate": "Overall success",
}


def rate_table(metrics, labels):
    lines = [
        "| Metric | " + " | ".join(f"`{prompt}`" for prompt in metrics) + " |",
        "|---|" + "---:|" * len(metrics),
    ]
    for key, label in labels.items():
        cells = []
        for block in metrics.values():
            count = block["counts"][key]
            fraction = f"{count['numerator']}/{count['denominator']}"
            cells.append(f"{_number(block[key], True)} ({fraction})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _markdown(report: dict) -> str:
    cfg = report["settings"]
    thinking = cfg["enable_thinking"]
    thinking_label = "unspecified" if thinking is None else str(thinking).lower()
    lines = [
        f"# Skeptic-Bench · Dev · {cfg['profile']}",
        "",
        f"Backend `{cfg['backend']}` · Model `{cfg['model']}` · Revision `{cfg['revision']}`",
        "",
        (
            f"Guidance `{cfg.get('guidance', 'baseline')}` · "
            f"Tool version `{cfg.get('tool_version', 'baseline')}`"
        ),
        "",
        f"Format retry cap {cfg['format_retries']} per episode · `enable_thinking` {thinking_label}",
        "",
        f"{cfg['n']} tasks per prompt. Each prompt uses the same task IDs.",
        "",
    ]
    if cfg["backend"] == "mock":
        lines += ["> **Offline protocol check only.** Scripted decisions and synthetic tokens.", ""]
    if report["resamples"]:
        lines += [
            (
                f"Brackets show 95% intervals from {report['resamples']} bootstrap draws. "
                "Each draw samples whole triplets on A and single tasks elsewhere."
            ),
            "",
        ]
    lines += [
        (
            "| Prompt | A · Triplet success | B · Detection | B · Recovery | Sampled success | "
            "Sampled reward | Sampled tool cost |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tracks = report["tracks"]
    for name in report["usage"]:
        a, b, d = (tracks[t][name] for t in ("paired", "observable", "deployment"))
        lines.append(
            f"| `{name}` | {_estimate(a['pdsr'], a['ci95']['pdsr'], True)} | "
            f"{_number(b['detection_rate'], True)} | "
            f"{_estimate(b['recovery_rate'], b['ci95']['recovery_rate'], True)} | "
            f"{d['success_rate']:.1%} | "
            f"{_estimate(d['expected_utility'], d['ci95']['expected_utility'])} | "
            f"{d['mean_cost']:.3f} |"
        )
    lines += [
        "",
        "## Response format and decision success across all tracks",
        "",
        "Counts show episodes. First response validity covers only the first reply in each episode.",
        "",
        *rate_table(report["format_metrics"], _FORMAT_LABELS),
        "",
        (
            "Format recovery requires a valid response after every sequence of malformed replies. "
            "The resulting decision may still be wrong. Episodes ending at a hard limit count "
            "as limit failures."
        ),
        "",
        (
            "Conditional decision success excludes every episode with a format error, including "
            "repaired errors. Eligible tasks can differ across prompts. Overall success includes "
            "every episode. Paired decision success (PDSR) keeps every matched triplet."
        ),
        "",
        "## Tool use and draft review across all tracks",
        "",
        *rate_table(report["behavior_metrics"], BEHAVIOR_LABELS),
        "",
        (
            "Pagination requires a visible next cursor. Completion covers every paginated "
            "source opened. Verification counts receipts for both checks. "
            "Review measures held drafts. Correction and regression use only failed or "
            "successful drafts respectively, graded separately at the time of the draft."
        ),
        "",
        "## Inference across all tracks",
        "",
        (
            "| Prompt | Calls/task | Input tokens | Output tokens | ms/task | Second passes | "
            "Format errors | Format retries | Truncated episodes | Estimated USD |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, u in report["usage"].items():
        lines.append(
            f"| `{name}` | {u['mean_calls']:.2f} | {u['prompt_tokens']} | "
            f"{u['completion_tokens']} | {u['mean_latency_ms']:.0f} | {u['second_passes']} | "
            f"{u['format_errors']} | {u['format_retries']} | {u['truncated']} | "
            f"{_number(u['estimated_usd'])} |"
        )
    lines += [
        "",
        (
            "Format errors count malformed responses. Truncated episodes include repaired replies. "
            "Tool cost is in simulator units. Token estimates use completed responses only. "
            "They exclude server rental and unreported retries. An em dash means unavailable."
        ),
        "",
        "## Failed episodes",
        "",
        "| Track | Prompt | Classification | Count |",
        "|---|---|---|---:|",
    ]
    errors = [
        f"| {track} | `{name}` | `{error}` | {count} |"
        for track, results in tracks.items()
        for name, metrics in results.items()
        for error, count in sorted(metrics["error_counts"].items())
    ]
    lines += errors or ["| All | All | None | 0 |"]
    lines += ["", f"Task selection SHA-256 `{cfg['selection_sha256']}`", ""]
    return "\n".join(lines)


def write_agent_report(work: Path, settings: dict, rows: list[dict], *, resamples: int, prices):
    by_prompt = defaultdict(list)
    for row in rows:
        by_prompt[row["policy"]].append(row)
    tracks = {}
    for track in ("paired", "observable", "deployment"):
        tracks[track] = {}
        for name, group in by_prompt.items():
            episodes = [r for r in group if r["track"] == track]
            summary = summarize(episodes, resamples=resamples, seed=settings["seed"])
            summary["format_metrics"] = _format_metrics(episodes)
            summary["behavior_metrics"] = behavior_metrics(episodes)
            tracks[track][name] = summary
    report = {
        "settings": settings,
        "resamples": resamples,
        "tracks": tracks,
        "usd_per_million": prices,
        "format_metrics": {name: _format_metrics(group) for name, group in by_prompt.items()},
        "behavior_metrics": {name: behavior_metrics(group) for name, group in by_prompt.items()},
        "usage": {name: _usage(group, prices) for name, group in by_prompt.items()},
    }
    (work / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (work / "report.md").write_text(_markdown(report), encoding="utf-8")
