"""Publish paired Dev results without copying model messages or tool arguments."""

import csv
import json
from collections import Counter
from html import escape
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory


def _summary_rows(result):
    for prompt, group in result["prompts"].items():
        for arm, summary in group["arms"].items():
            row = {"prompt": prompt, "arm": arm}
            row.update({k: v for k, v in summary.items() if k not in ("counts", "ci95")})
            for key, counts in summary["counts"].items():
                row.update({f"{key}_{k}": v for k, v in counts.items()})
            for key, bounds in summary["ci95"].items():
                row[f"{key}_low"], row[f"{key}_high"] = bounds or (None, None)
            yield row


def _task_rows(result):
    for prompt, group in result["prompts"].items():
        for task in group["tasks"]:
            row = {"prompt": prompt, **{k: v for k, v in task.items() if k != "arms"}}
            for arm, details in task["arms"].items():
                for key, value in details.items():
                    row[f"{arm}_{key}"] = " > ".join(value) if key == "actions" else value
            yield row


def _csv(path, rows):
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def _figure(result):
    rows = list(_summary_rows(result))
    height = 104 + 32 * len(rows)
    cost_max = max(1, ceil(max(row["mean_cost"] for row in rows)))
    title = f"Dev {result['suite']} · {result['backend']} · Success and simulated tool cost"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui,sans-serif" fill="#172e46" font-size="14">',
        f'<text x="20" y="30" font-size="18" font-weight="bold">{escape(title)}</text>',
        '<text x="20" y="64">Prompt</text><text x="142" y="64">Arm</text>',
        '<text x="216" y="64">Success rate · 0–100%</text>',
        f'<text x="532" y="64">Mean cost · 0–{cost_max} units</text>',
    ]
    for i, row in enumerate(rows):
        y = 95 + i * 32
        svg.append(f'<text x="20" y="{y}">{escape(row["prompt"])}</text>')
        svg.append(f'<text x="142" y="{y}" font-weight="bold">{escape(row["arm"])}</text>')
        for x, key, scale, color, fmt in (
            (216, "success_rate", 1, "#16736b", ".1%"),
            (532, "mean_cost", cost_max, "#3f609b", ".2f"),
        ):
            width = 220 * row[key] / scale
            svg.extend(
                [
                    f'<rect x="{x}" y="{y - 12}" width="220" height="13" fill="#edf1f6"/>',
                    f'<rect x="{x}" y="{y - 12}" width="{width:.2f}" height="13" fill="{color}"/>',
                    f'<text x="{x + 231}" y="{y}">{row[key]:{fmt}}</text>',
                ]
            )
    return "\n".join([*svg, "</g></svg>"])


def _table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def _primary(metrics, intervals, *, delta=False):
    for key, fmt in (
        ("expected_utility", ".3f"),
        ("pdsr", ".1%"),
        ("success_rate", ".1%"),
        ("mean_cost", ".2f"),
    ):

        def display(value, fmt=fmt):
            if delta and fmt == ".1%":
                return f"{value * 100:.1f} pp"
            return format(value, fmt)

        value = display(metrics[key])
        if bounds := intervals[key]:
            value += f" [{display(bounds[0])}, {display(bounds[1])}]"
        yield value


def _rate(summary, key):
    counts = summary["counts"][key]
    if not counts["denominator"]:
        return "—"
    return f"{counts['numerator']}/{counts['denominator']}"


def _diagnostics(group):
    tasks = group["tasks"]
    arms = group["arms"]
    faults = sorted({t["fault"] for t in tasks})
    rows = []
    for fault in faults:
        cases = [t for t in tasks if t["fault"] == fault]
        rows.append(
            [fault, *(f"{sum(t['arms'][a]['success'] for t in cases)}/{len(cases)}" for a in arms)]
        )
    yield "### Success by fault"
    yield _table(["Fault", *arms], rows)
    examples = []
    for arm in arms:
        failures = [t for t in tasks if not t["arms"][arm]["success"]]
        counts = Counter(t["arms"][arm]["error"] for t in failures)
        if not counts:
            continue
        error, count = counts.most_common(1)[0]
        t = next(t for t in failures if t["arms"][arm]["error"] == error)
        solved = ", ".join(a for a in arms if t["arms"][a]["success"]) or "—"
        actions = " → ".join(t["arms"][arm]["actions"])
        examples.append([arm, f"{error} ({count})", t["task_id"], t["fault"], solved, actions])
    if examples:
        yield "### One example of each arm’s most frequent error"
        yield _table(["Arm", "Error (count)", "Task", "Fault", "Solved by", "Actions"], examples)


def _markdown(result):
    first = next(iter(result["sources"].values()))["settings"]
    yield f"# SkepticRL · Dev {result['suite']} · {first['model']}"
    if result["backend"] == "mock":
        yield "**Offline scripted fixture.** Scores and token counts are synthetic."
    else:
        yield f"Recorded model revision `{first['revision']}`. Each prompt uses the same tasks."
    yield _table(
        ["Arm", "Run ID", "Guidance", "Tools", "Thinking"],
        (
            [
                arm,
                src["run_id"],
                s.get("guidance", "baseline"),
                s.get("tool_version", "baseline"),
                {None: "—", True: "on", False: "off"}[s["enable_thinking"]],
            ]
            for arm, src in result["sources"].items()
            for s in [src["settings"]]
        ),
    )
    yield (
        "Utility is the mean reward on sampled-risk tasks only. PDSR is the fraction of triplets "
        "with all three decisions correct. Success and mean simulated tool cost cover all tasks. "
        "Gains and losses count individual tasks that changed success status."
    )
    if result["resamples"]:
        yield (
            f"Brackets show 95% paired bootstrap intervals from {result['resamples']:,} "
            f"draws with seed {result['bootstrap_seed']}. Each track is sampled separately. "
            "Triplets stay together, and all arms share each draw. Small cohorts limit precision."
        )
    yield "![Success and simulated tool cost by prompt and arm](success-cost.svg)"
    metrics = ["Utility", "PDSR", "Success", "Mean cost"]
    for prompt, group in result["prompts"].items():
        arms = group["arms"]
        n = next(iter(arms.values()))
        yield f"## {prompt} · {n['n']} tasks per arm · {n['n_deployment']} sampled-risk tasks"
        yield _table(["Arm", *metrics], ([a, *_primary(s, s["ci95"])] for a, s in arms.items()))
        yield "### Paired differences"
        yield _table(
            ["Difference", "Gains", "Losses", *metrics],
            (
                [
                    f"{p['right']} − {p['left']}",
                    p["wins"],
                    p["losses"],
                    *_primary(p["delta"], p["ci95"], delta=True),
                ]
                for p in group["pairs"]
            ),
        )
        yield "### Diagnostics"
        yield (
            "Recovery covers recoverable faults on the observable track. Abstention recall "
            "covers all unrecoverable tasks. Verification requires a count and freshness check. "
            "Pagination requires an observed next page. Errors and truncations count affected "
            "episodes once. Conditional success covers episodes with zero format errors, so "
            "eligible tasks may vary by arm. Token columns show episode means."
        )
        rates = (
            "recovery_rate",
            "abstention_recall",
            "verification_rate",
            "pagination_completion_rate",
            "cursor_error_rate",
            "format_error_rate",
            "conditional_decision_success",
            "truncation_rate",
        )
        yield _table(
            [
                "Arm",
                "Recovery",
                "Abstention",
                "Verified",
                "Pages complete",
                "Cursor error",
                "Format error",
                "Conditional success",
                "Truncated",
                "Input tokens",
                "Output tokens",
            ],
            (
                [
                    a,
                    *(_rate(s, key) for key in rates),
                    round(s["mean_prompt_tokens"]),
                    round(s["mean_completion_tokens"]),
                ]
                for a, s in arms.items()
            ),
        )
        yield from _diagnostics(group)
    yield "[All estimates](comparison.json) · [Summary](summary.csv) · [Matched tasks](tasks.csv)"


def _selection(result, arm):
    if (
        result["suite"] != "pilot"
        or result["backend"] != "vllm"
        or set(result["sources"]) != {"A", "B", "AB"}
        or arm not in result["sources"]
    ):
        raise ValueError("Only a complete real Standard Pilot comparison can be frozen")
    return {
        "arm": arm,
        "prompt": "standard",
        "settings": result["sources"][arm]["settings"],
        "sources": {
            label: {k: source[k] for k in ("run_id", "config_sha256", "episodes_sha256")}
            for label, source in result["sources"].items()
        },
    }


def write_comparison(out: Path, result: dict, *, freeze: str | None = None) -> Path:
    """Keep a reviewed choice tied to its original evidence across report regeneration."""
    frozen = out / "frozen-config.json"
    selection = _selection(result, freeze) if freeze else None
    if frozen.exists():
        saved = json.loads(frozen.read_bytes())
        if not isinstance(saved, dict) or "arm" not in saved:
            raise ValueError("Existing frozen configuration is invalid. Use another --out")
        if saved != (selection or _selection(result, saved["arm"])):
            raise ValueError("Existing frozen choice or source data differs. Use another --out")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        (work / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        _csv(work / "summary.csv", _summary_rows(result))
        _csv(work / "tasks.csv", _task_rows(result))
        (work / "success-cost.svg").write_text(_figure(result), encoding="utf-8")
        (work / "comparison.md").write_text("\n\n".join(_markdown(result)) + "\n", encoding="utf-8")
        if selection and not frozen.exists():
            (work / frozen.name).write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
        for file in work.iterdir():
            file.replace(out / file.name)
    return out / "comparison.md"
