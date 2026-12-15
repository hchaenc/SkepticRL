"""Aggregate-only Week 3D.1 report from replayed model and scripted trajectories."""

from .comparison_report import _primary, _rate, _table
from .skills import SKILL_LABELS

_METRICS = ("Utility", "PDSR", "Success", "Mean cost")


def _fraction(count):
    if not count["denominator"]:
        return "—"
    return f"{count['numerator']}/{count['denominator']}"


_PAIRED_LABELS = {
    "conflict_recovery_rate": "Conflict recovery",
    "missing_records_recall": "Valid refusal on unavailable tasks",
    "false_refusal_rate": "Any refusal on answerable tasks",
    "freshness_check_rate": "Primary freshness checked",
    "pagination_completion_rate": "All paginated sources completed",
    "unfinished_replica_rate": "Unfinished backup",
    "clean_success_rate": "Clean success",
    "eligible_cursor_error_rate": "Eligible cursor error",
    "replica_read_rate": "Backup receipt",
    "shared_unfinished_replica_rate": "Unfinished backup on common tasks",
}


def _observed(count):
    if not count["denominator"]:
        return "—"
    return f"{_fraction(count)} ({count['numerator'] / count['denominator']:.1%})"


def _skill_row(key, metric):
    delta = metric["delta"]
    interval = metric["ci95"]
    p = metric["mcnemar_p"]
    return [
        _PAIRED_LABELS[key],
        _fraction(metric["left"]),
        _fraction(metric["right"]),
        "—" if delta is None else f"{100 * delta:+.1f}",
        "—" if interval is None else f"[{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]",
        metric["valid_draws"],
        "—" if metric["left_only"] is None else metric["left_only"],
        "—" if metric["right_only"] is None else metric["right_only"],
        "—" if p is None else f"{p:.4g}",
    ]


def _skill_tables(report):
    yield "## Paired skill differences"
    yield (
        "Changes are right minus left in percentage points. A negative change in errors, "
        "unfinished reads or false refusals is favorable. Draws with an empty denominator "
        "drop out for that contrast. Left-only and right-only count events on just one side, "
        "including adverse events. Exact two-sided McNemar p-values are exploratory and "
        "unadjusted. Dashes mark undefined or inapplicable statistics."
    )
    for pair in report["skill_pairs"]:
        left, right = pair["left"], pair["right"]
        yield f"### {right} − {left}"
        for tier in ("primary", "secondary"):
            yield f"**{tier.title()} skills**"
            yield _table(
                [
                    "Metric",
                    left,
                    right,
                    "Δ pp",
                    "95% CI",
                    "Valid draws",
                    "Left only",
                    "Right only",
                    "McNemar p",
                ],
                (_skill_row(k, pair["metrics"][k]) for k in report["skill_protocol"][tier]),
            )


def _sections(report):
    arms = report["arms"]
    models = report["sources"]["models"]
    base = arms["base"]
    service = report["sources"].get("service")
    yield f"# Dev skill retention · {base['n']} tasks outside the Pilot"
    if report["backend"] == "mock":
        yield "**Offline mock.** The base column is a scripted fixture. No model was measured."
    else:
        model = service["base_model"] if service else models["base"]["model"]
        yield (
            f"The base model is {model} at revision "
            f"{models['base']['revision']}. Standard AB uses pagination guidance, "
            "clarified tools, thinking off and temperature zero."
        )
        if "full" in models:
            yield (
                f"Both adapters use update {models['full']['update']}. Base was measured again "
                "on the same service. See JSON for the launch and checkpoint digests."
            )
        else:
            yield "This baseline contains no fine-tuned model results."
    yield (
        f"Utility includes failures on the {base['n_deployment']} sampled-risk tasks. "
        f"These include {base['counts']['sampled_fault_success']['denominator']} actual faults. "
        "PDSR requires all three siblings to succeed. Success and mean tool cost use all tasks. "
        "Brackets show paired 95% percentile intervals from "
        f"{report['resamples']:,} shared draws with seed {report['bootstrap_seed']}, "
        "resampling within each track and keeping triplets intact."
    )
    yield _table(["Policy", *_METRICS], ([a, *_primary(s, s["ci95"])] for a, s in arms.items()))
    yield "## Decisions by opportunity"
    yield _table(
        [
            "Policy",
            "Sampled clean",
            "Sampled fault",
            "Triplet clean",
            "Recovery",
            "Refusal",
            "Complete triplets",
            "Valid refusals across tracks",
        ],
        (
            [
                a,
                _rate(s, "sampled_clean_success"),
                _rate(s, "sampled_fault_success"),
                *(_fraction(c) for c in s["triplet_counts"].values()),
                _rate(s, "pdsr"),
                _rate(s, "abstention_recall"),
            ]
            for a, s in arms.items()
        ),
    )
    yield _table(
        ["Policy", "Mean sampled cost", "Mean sampled clean cost"],
        (
            [
                a,
                format(s["sampled_mean_cost"], ".2f"),
                format(s["sampled_clean_mean_cost"], ".2f")
                if s["sampled_clean_mean_cost"] is not None
                else "—",
            ]
            for a, s in arms.items()
        ),
    )
    yield "## Backup use and completion"
    yield _table(
        ["Policy", "Backup receipt / all", "Paginated backups", "Unfinished / paginated"],
        (
            [
                label,
                _observed(s["skills"]["counts"]["replica_read_rate"]),
                s["skills"]["counts"]["unfinished_replica_rate"]["denominator"],
                _observed(s["skills"]["counts"]["unfinished_replica_rate"]),
            ]
            for label, s in arms.items()
        ),
    )
    yield (
        "Only interpret a lower unfinished rate as evidence of improved paging if backup "
        "receipt coverage is maintained. Even then, check completion on the tasks where both "
        "policies encountered a paginated backup. This shared subset depends on their decisions."
    )
    yield "## Skills across all tracks"
    yield (
        "Cells give successes or events over eligible cases. A dash means no opportunity. "
        "An unfinished source counts once per episode and source that issued a cursor. "
        "Both proof types are available on stale unavailable tasks. Either valid reason earns "
        "recall for each applicable opportunity. Proof usage credits only the reason submitted."
    )
    yield _table(
        ["Metric", *arms],
        (
            [label, *(_rate(s["skills"], k) for s in arms.values())]
            for k, label in SKILL_LABELS.items()
        ),
    )
    yield "## Model format and generation"
    yield _table(
        [
            "Model",
            "Episodes with format errors",
            "Correct without errors / error-free",
            "Episodes with truncation",
            "Mean output tokens",
        ],
        (
            [
                a,
                _rate(arms[a]["format"], "episode_format_error_rate"),
                _rate(arms[a]["format"], "conditional_decision_success"),
                arms[a]["truncated_episodes"],
                round(arms[a]["mean_completion_tokens"], 1),
            ]
            for a in models
        ),
    )
    yield "## Paired differences"
    yield (
        "Adaptive+ minus model is the utility gap. A smaller gap is better. "
        "Zero-width intervals on constant outcomes do not establish population certainty. "
        "This deterministic check cannot establish stochastic readiness for GRPO."
    )
    yield _table(
        ["Difference", *_METRICS],
        (
            [f"{p['right']} − {p['left']}", *_primary(p["delta"], p["ci95"], delta=True)]
            for p in report["pairs"]
        ),
    )

    if report.get("skill_pairs"):
        yield from _skill_tables(report)


def skill_markdown(result):
    return "\n\n".join(_sections(result)) + "\n"
