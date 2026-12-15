"""Aggregate-only report for the exploratory sampling protocol."""

_EVENTS = {
    "success": "Success",
    "high_attempt": "High risk · attempted check",
    "high_receipt": "High risk · obtained evidence",
    "high_count": "High risk · count",
    "high_freshness": "High risk · primary timestamp",
    "high_replica": "High risk · replica read",
    "high_valid_refusal": "High risk and unavailable · valid refusal",
    "low_direct_submission": "Low risk · submitted without checks",
    "low_correct_direct": "Low risk · correct direct computation",
    "false_refusal": "Answerable · any refusal",
}
_FEASIBILITY = {
    "high_direct_and_checked": "High risk · both routes",
    "high_fault_rescue": "High-risk faults · checked success and direct failure",
    "high_valid_refusal": "High risk and unavailable · valid refusal",
    "low_correct_direct": "Low risk · correct direct computation",
    "mixed_success_failure": "Both success and failure",
    "cost_only_share": "Cost-only share of varying groups",
}
_DIVERSITY = {
    "mean_distinct_sequences": "Mean distinct tool sequences",
    "mean_distinct_argument_paths": "Mean distinct calls with arguments",
    "mean_reward_std": "Mean within-task reward SD",
    "mean_reward_range": "Mean within-task reward range",
    "multiple_sequences": "Multiple tool sequences",
    "multiple_argument_paths": "Multiple paths including arguments",
    "reward_variation": "Reward variation",
    "mixed_success_failure": "Both success and failure",
    "alternative_routes": "Success and failure via different calls",
    "direct_and_checked": "Both a direct submission and a check with evidence",
    "cost_only": "All successful, only cost changes reward",
    "failure_only_variation": "All failed with varying rewards",
    "nonzero_advantages": "Nonzero advantages (rollouts)",
}


def _rate(event):
    if event["rate"] is None:
        return "—"
    return f"{event['numerator']}/{event['denominator']} ({event['rate']:.1%})"


def _table(lines, arms, label, rows):
    lines.extend(["", "| " + " | ".join([label, *arms]) + " |", "|---|" + "---:|" * len(arms)])
    for name, values in rows.items():
        lines.append("| " + " | ".join([name, *values]) + " |")


def _feasibility_table(lines, arms):
    lines.extend(
        [
            "",
            (
                "Pilot criteria count distinct deployment tasks. Only trained adapters on the frozen "
                "population are eligible. A dash means no eligible samples. The cost criterion uses "
                "only tasks with reward variation."
            ),
        ]
    )
    rows = {}
    for key, name in _FEASIBILITY.items():
        measures = [a["feasibility"][key] for a in arms.values()]
        rule = measures[0]
        target = (
            f"≤{rule['maximum_percent']}%"
            if "maximum_percent" in rule
            else f"≥{rule['minimum_tasks']}/{rule['expected_denominator']}"
        )
        values = []
        for arm, measure in zip(arms.values(), measures, strict=True):
            tag = ""
            if arm["status"] != "diagnostic_only":
                tag = " · met" if measure["met"] else " · review"
            values.append(_rate(measure) + tag)
        rows[f"{name} ({target})"] = values
    _table(lines, arms, "Pilot criterion", rows)


def _source_cell(source):
    tasks = source["tasks"]["numerator"]
    nonzero = source["nonzero_advantages"]
    share = source["share_of_nonzero"]["rate"]
    fraction = "—" if share is None else f"{share:.1%}"
    return (
        f"{tasks} · {nonzero['numerator']}/{nonzero['denominator']} · {fraction}" if tasks else "—"
    )


def _signal_tables(lines, arms):
    lines.extend(
        [
            "",
            "## Deployment by risk and actual fault",
            "",
            (
                "Low risk is 1–5%, mid risk 7.5–20%, high risk 30–80%. The route count covers "
                "tasks with an unchecked submission and a rollout that obtained evidence. "
                "Compare mean rewards within each such task. A positive gap means the checked "
                "mean exceeds the direct mean. The mean gap weights these tasks equally."
            ),
            "",
            (
                "Rescue counts faulty tasks with at least one checked success and one direct "
                "failure, divided by all faulty tasks in the row. Neither contrast establishes causality."
            ),
        ]
    )
    routes, contributions = {}, {}
    for band in ("all", "low", "mid", "high"):
        for subset in ("all", "clean", "fault"):
            for name, arm in arms.items():
                signal = arm["tracks"]["deployment"]["signals"][band][subset]
                if not signal["n_tasks"]:
                    continue
                label = f"{band} / {subset} / {name}"
                gap = signal["mean_checked_minus_direct"]
                routes[label] = [
                    _rate(signal["direct_and_checked"]),
                    _rate(signal["checked_reward_advantage"]),
                    "—" if gap is None else f"{gap:+.4f}",
                    _rate(signal["verification_rescue_rate"]),
                ]
                contributions[label] = [
                    _rate(signal["nonzero_advantages"]),
                    *(
                        _source_cell(signal["by_source"][k])
                        for k in (
                            "mixed_success_failure",
                            "cost_only",
                            "failure_only_variation",
                            "constant",
                        )
                    ),
                ]
    _table(
        lines,
        ["Both routes", "Positive gap among both", "Mean gap", "Rescue"],
        "Risk / state / arm",
        routes,
    )
    lines.extend(
        [
            "",
            "### Sources of nonzero advantages",
            "",
            (
                "Each source cell gives the number of tasks, nonzero advantages over rollouts "
                "from those tasks, and their share of the row's nonzero advantages. Each task "
                "contributes to exactly one source within its row. Totals overlap their subgroups."
            ),
        ]
    )
    _table(
        lines,
        ["Nonzero / rollouts", "Mixed", "Cost only", "All failed, varying", "Constant"],
        "Risk / state / arm",
        contributions,
    )


def exploration_markdown(result):
    design, arms = result["design"], result["arms"]
    lines = [
        "# Week 3D.2 · Standard AB exploration",
        "",
        f"Dev {design['profile']} · {design['rollouts_per_task']} rollouts per task.",
        "",
    ]
    for name, arm in arms.items():
        tasks = sum(t["n_tasks"] for t in arm["tracks"].values())
        n = sum(t["n_rollouts"] for t in arm["tracks"].values())
        lines.append(f"- {name} · {tasks:,} tasks · {n:,} rollouts")
    lines.append("")
    if design["fixture"]:
        lines.append("**Scripted rehearsal only.** Alternating Direct and Verify uses no model.")
    else:
        lines.append(
            f"Thinking off · temperature {design['temperature']} · top-p {design['top_p']} "
            f"· seed root {design['seed']} · workers {design.get('workers', '—')}. Each task has eight distinct seeds."
        )
    lines.extend(
        [
            "",
            (
                "Only the remaining Dev deployment track of a trained adapter counts toward the minima. "
                "No result authorizes GRPO automatically. Review how often decisions change within a task."
            ),
        ]
    )
    checks = {"Status": [arm["status"] for arm in arms.values()]}
    for key in next(iter(arms.values()))["checks"]:
        label = _EVENTS.get(key) or _DIVERSITY[key]
        checks[label] = []
        for arm in arms.values():
            group = "events" if key in _EVENTS else "diversity"
            metric = arm["tracks"]["deployment"][group][key]
            value = "observed" if arm["checks"][key] else "absent"
            checks[label].append(value if metric["denominator"] else "—")
    _table(lines, arms, "Deployment minimum", checks)
    _feasibility_table(lines, arms)
    fallback = result.get("weighted_fallback", {})
    if "coverage" in fallback:
        rule = design["weighted_fallback"]
        rows = fallback["coverage"]
        high, fault = rule["routes"]["eligible"], rule["rescue"]["eligible"]
        lines.extend(["", f"## Weighted {rule['optional_weight']} · {fallback['status']}"])
        _table(
            lines,
            rows,
            "High-risk deployment tasks",
            {
                "Both routes": [f"{row['high_both']}/{high}" for row in rows.values()],
                "Faults with both routes": [
                    f"{row['high_fault_both']}/{fault}" for row in rows.values()
                ],
                "Faults rescued": [f"{row['high_fault_rescue']}/{fault}" for row in rows.values()],
            },
        )
        lines.extend(
            [
                "",
                (
                    "Review skills, format failures and evidence handling before any follow-up. "
                    "The fallback never launches training or changes a GRPO decision."
                ),
                "",
                f"Fallback protocol SHA-256 `{design['weighted_fallback_sha256']}`.",
            ]
        )
    _signal_tables(lines, arms)
    lines.extend(
        [
            "",
            "## Track details",
            "",
            (
                "Each event cell gives rollouts "
                "and the number of distinct contributing tasks among eligible tasks. A dash means "
                "no eligible samples. Checks may overlap."
            ),
            "",
            (
                "Diversity rates count tasks except for nonzero advantages, which count rollouts. "
                "A changed final argument can change a path. Use the direct submission and evidence "
                "row to see whether the same task elicited both behaviors."
            ),
        ]
    )
    for track in ("deployment", "paired", "observable"):
        included = {
            name: arm["tracks"][track]
            for name, arm in arms.items()
            if arm["tracks"][track]["n_tasks"]
        }
        if not included:
            continue
        data = list(included.values())
        lines.extend(["", f"### {track.title()} · {data[0]['n_tasks']} tasks"])
        events = {}
        for key, label in _EVENTS.items():
            values = [d["events"][key] for d in data]
            events[label] = [
                f"{_rate(v)} · {v['contributing_tasks']}/{v['eligible_tasks']} tasks"
                if v["eligible_tasks"]
                else "—"
                for v in values
            ]
        _table(lines, included, "Event", events)
        diversity = {}
        for key, label in _DIVERSITY.items():
            values = [d["diversity"][key] for d in data]
            diversity[label] = [
                _rate(v) if isinstance(v, dict) else "—" if v is None else f"{v:.4f}"
                for v in values
            ]
        _table(lines, included, "Within-task variation", diversity)
    lines.extend(
        [
            "",
            "## Sampling quality on each arm’s collected tasks",
            "",
            "Compare rates across arms only when they cover the same tasks.",
        ]
    )
    diagnostics = {}
    for key, label in (
        ("episode_format_error_rate", "At least one format error"),
        ("terminal_format_error_rate", "Terminal format error"),
        (
            "conditional_decision_success",
            "Success without any format errors, among error-free rollouts",
        ),
    ):
        diagnostics[label] = [
            _rate({**v["format"]["counts"][key], "rate": v["format"][key]}) for v in arms.values()
        ]
    for key in ("truncations", "prompt_tokens", "completion_tokens"):
        diagnostics[key.replace("_", " ").capitalize()] = [
            f"{v['usage'][key]:,}" for v in arms.values()
        ]
    _table(lines, arms, "Measure", diagnostics)
    return "\n".join(lines) + "\n"
