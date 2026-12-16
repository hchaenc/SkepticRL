"""Prospective engineering screen for HF/vLLM drift. No Dev or GRPO decisions."""

from collections import Counter, defaultdict
from math import fsum
from random import Random
from statistics import fmean

ARMS = ("base", "full", "selective")

# Fixed before any unforced HF-vLLM episodes. Rates use eligible episodes only.
RULES = {
    "greedy_max_disagreements": {
        "first_move": 4,
        "checked": 4,
        "success": 4,
        "valid_refusal": 2,
        "false_refusal": 2,
        "format_error": 2,
    },
    "sample_max_absolute_gap": {
        "first_count": 0.10,
        "checked": 0.10,
        "success": 0.10,
        "valid_refusal": 0.10,
        "false_refusal": 0.10,
        "format_error": 0.05,
    },
    "sample_risk_max_absolute_gap": {"first_count": 0.15, "checked": 0.15, "success": 0.15},
    "first_count_min_larger_total": 10,
    "first_count_min_ratio": 0.5,
    "bootstrap": {"draws": 1000, "seed": 42, "unit": "underlying_pair"},
}


def _interval(deltas):
    # All risk siblings and their repeated draws stay in one cluster.
    means = [fmean(group) for group in deltas.values()]
    rng = Random(RULES["bootstrap"]["seed"])
    n = RULES["bootstrap"]["draws"]
    draws = sorted(fsum(rng.choices(means, k=len(means))) / len(means) for _ in range(n))
    return [draws[n // 40], draws[-1 - n // 40]]


def _metric(rows, field):
    pairs = [(r["pair"], r["hf"][field], r["vllm"][field]) for r in rows]
    if any((a is None) != (b is None) for _, a, b in pairs):
        raise ValueError("Different eligibility within a matched pair")
    pairs = [(k, a, b) for k, a, b in pairs if a is not None]
    if not pairs:
        raise ValueError(f"No eligible population for {field}")
    left = sum(a for _, a, _ in pairs)
    right = sum(b for _, _, b in pairs)
    deltas = defaultdict(list)
    for key, a, b in pairs:
        deltas[key].append(int(b) - int(a))
    if len({len(x) for x in deltas.values()}) != 1:
        raise ValueError("Unequal numbers of observations per ledger")
    return {
        "n": len(pairs),
        "pairs": len(deltas),
        "hf": left,
        "vllm": right,
        "gap": (right - left) / len(pairs),
        "ci95": _interval(deltas),
    }


def summarize(rows):
    """Rows are joined on scenario, risk and seed, never by generated output."""
    failures = []
    greedy = [r for r in rows if r["mode"] == "greedy"]
    sampled = [r for r in rows if r["mode"] == "sample"]
    if (len(greedy), len(sampled)) != (48, 192):
        raise ValueError("Incomplete paired behavior cohort")
    match = {}
    for key, limit in RULES["greedy_max_disagreements"].items():
        if key == "first_move":
            stats = {"n": len(greedy)}
            # None is itself a result when a model never makes a decision.
        else:
            stats = _metric(greedy, key)
        count = sum(r["hf"][key] != r["vllm"][key] for r in greedy)
        match[key] = {**stats, "disagreements": count}
        if count > limit:
            failures.append(f"greedy.{key}")

    def rates(name, subset, limits):
        values = {}
        for field, limit in limits.items():
            stats = _metric(subset, field)
            values[field] = stats
            if abs(stats["gap"]) > limit:
                failures.append(f"{name}.{field}")
        return values

    sample = rates("sample", sampled, RULES["sample_max_absolute_gap"])
    # Also detect large relative losses when absolute frequency is small.
    count = sample["first_count"]
    low, high = sorted([count["hf"], count["vllm"]])
    if (
        high >= RULES["first_count_min_larger_total"]
        and low < high * RULES["first_count_min_ratio"]
    ):
        failures.append("sample.first_count_ratio")
    risks = {}
    for risk in (0.01, 0.8):
        subset = [r for r in sampled if r["risk"] == risk]
        if len(subset) != 96:
            raise ValueError("Unexpected sampled risk strata")
        risks[str(risk)] = rates(f"risk.{risk}", subset, RULES["sample_risk_max_absolute_gap"])

    first_moves = {
        mode: {
            side: dict(sorted(Counter(r[side]["first_move"] or "none" for r in subset).items()))
            for side in ("hf", "vllm")
        }
        for mode, subset in (("greedy", greedy), ("sample", sampled))
    }
    return {
        "first_moves": first_moves,
        "greedy": match,
        "sample": sample,
        "risk": risks,
        "flags": failures,
        "first_count_sparse": high < RULES["first_count_min_larger_total"],
        "no_checks": max(sample["checked"][a] for a in ("hf", "vllm")) == 0,
    }


def decision(arms, *, mock, numerical_ok):
    if mock:
        return "diagnostic_only"
    if set(arms) != set(ARMS):
        raise ValueError("Cannot decide from missing arms")
    if any(v["flags"] for v in arms.values()):
        return "review_backend"
    if any(v["no_checks"] for v in arms.values()) or arms["selective"]["first_count_sparse"]:
        return "insufficient_signal"
    return "eligible_for_fresh_preflight" if numerical_ok else "deployment_only_review"


def markdown(report):
    lines = [
        "# HF and vLLM behavior screen",
        "",
        f"**{report['decision']}** · {report['experiment_sha256']}",
        "",
        "Synthetic controls only. No formal proof, Dev results or GRPO decision.",
    ]
    if report["mock"]:
        lines.append("Scripted rehearsal. Both columns use the same fixture, with no model calls.")
    else:
        lines.extend(
            [
                "",
                "## Original reference checks",
                "",
                "| Model | Identity | Absolute limits | RMSE | Max error |",
                "|---|---|---|---:|---:|",
            ]
        )
        for arm in ARMS:
            d = report["distances"][arm]
            lines.append(
                f"| {arm} | {d['identity_ok']} | {d['numerical_ok']} | "
                f"{d['rmse'][arm]:.5f} | {d['max_absolute']:.5f} |"
            )
    lines.extend(
        [
            "",
            "Counts use eligible episodes. Gaps are vLLM minus HF in percentage points.",
            "Intervals resample complete ledger pairs. Limits use unrounded counts and rates.",
        ]
    )
    for arm, data in report["arms"].items():
        lines.extend(
            [
                "",
                f"## {arm}",
                "",
                "Flags · " + (", ".join(data["flags"]) or "none"),
                "",
                "| Mode | Metric | n | HF | vLLM | Gap [95% interval] | Disagreements |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for mode in ("greedy", "sample", *data["risk"]):
            metrics = data[mode] if mode in data else data["risk"][mode]
            for key, d in metrics.items():
                gap = "—"
                if "ci95" in d:
                    lo, hi = d["ci95"]
                    gap = f"{100 * d['gap']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                lines.append(
                    f"| {mode} | {key} | {d['n']} | {d.get('hf', '—')} | "
                    f"{d.get('vllm', '—')} | {gap} | {d.get('disagreements', '—')} |"
                )
        lines.extend(["", "| Mode | First decision | HF | vLLM |", "|---|---|---:|---:|"])
        for mode, sides in data["first_moves"].items():
            for tool in sorted(sides["hf"].keys() | sides["vllm"].keys()):
                lines.append(
                    f"| {mode} | {tool} | {sides['hf'].get(tool, 0)} | {sides['vllm'].get(tool, 0)} |"
                )
        if data["no_checks"]:
            lines.append("\nNeither backend obtained evidence during sampling.")
        if data["first_count_sparse"]:
            lines.append("\nFewer than ten sampled first counts on either backend.")
    return "\n".join(lines) + "\n"
