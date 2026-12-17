"""Train-only short runs. Reproduce stopping decisions from sealed window evidence."""

from ..evaluation.comparison_report import _table
from . import grpo_alarms as alarms
from . import grpo_continuous as continuous
from . import grpo_monitor as monitor
from .grpo_schedule import STEPS, WINDOW


def protocol():
    spec = monitor.protocol()
    del spec["check_after_update"]
    spec.update(
        schema="orders-grpo-short-monitor-v1",
        greedy_phases=["before", "after_reload"],
        each_step=alarms.protocol(),
    )
    spec["continuous"]["diagnostic_only"] = False
    return spec


def review(panels, curves, rows, n, *, initial, final, summarize_window=alarms.summarize):
    """A stop must end the run at the first alarm, even if reload looks better."""
    if not 1 <= n <= STEPS or len(rows) != n * WINDOW:
        raise ValueError("Incomplete short optimizer windows")
    expected = {"before": initial, "after": final}
    if set(panels) != set(expected) or any(
        panels[k]["policy_sha256"] != sha for k, sha in expected.items()
    ):
        raise ValueError("Missing or stale short behavior panel")
    counts = {k: monitor.counts(panels[k]["rows"]) for k in expected}
    before = continuous.summarize(curves["before"]["rows"])
    issues, signals = {}, []
    for i in range(n):
        phase = f"step_{i + 1}"
        signal = summarize_window(rows[i * WINDOW : (i + 1) * WINDOW])
        signals.append(signal)
        current = continuous.summarize(curves[phase]["rows"])
        issues[phase] = alarms.reasons(before, current, signal)
        if issues[phase] and i + 1 != n:
            raise ValueError("Training continued after a short-run alarm")
    if n < STEPS and not issues[f"step_{n}"]:
        raise ValueError("Short run stopped without an update alarm")
    issues["after"] = monitor.reasons(counts["before"], counts["after"])
    issues["after"] += alarms.logit_reasons(before, continuous.summarize(curves["after"]["rows"]))
    return {
        "decision": "HOLD" if any(issues.values()) else "REVIEW",
        "stopped_early": n < STEPS,
        "reasons": issues,
        "counts": counts,
        "signals": signals,
    }


def decision_line(report):
    review = report["monitor"]
    label = f"{review['decision']} · arm {report['plan']['arm'].upper()} · {len(report['steps'])}/{STEPS} updates"
    issues = [
        f"{phase} {', '.join(keys)}" for phase, keys in sorted(review["reasons"].items()) if keys
    ]
    return label + " · " + (" / ".join(issues) or "manual review required")


def markdown(review):
    stats = review["continuous"]
    initial = stats[0]

    def score(row):
        low, high, gap = row["low"]["log_odds"], row["high"]["log_odds"], row["delta_log_odds"]
        return [
            row["phase"],
            f"{low:+.3f}",
            f"{high:+.3f}",
            f"{gap:+.3f}",
            f"{low - initial['low']['log_odds']:+.3f}",
            f"{high - initial['high']['log_odds']:+.3f}",
            f"{gap - initial['delta_log_odds']:+.3f}",
            ", ".join(review["reasons"].get(row["phase"], [])) or "—",
        ]

    coverage, sources = [], []
    for i, signal in enumerate(review["signals"], 1):
        for band in ("low", "mid", "high"):
            r = signal[band]
            rate = f"{r['direct_rate']:.1%}" if r["rollouts"] else "—"
            coverage.append(
                [
                    i,
                    band,
                    f"{r['direct_submissions']}/{r['rollouts']}",
                    rate,
                    f"{r['direct_tasks']}/{r['groups']}",
                    r["mixed_rescues"],
                    f"{r['abs_advantage_sum']:.5f}",
                ]
            )
            for name, item in sorted(r["by_source"].items()):
                if item["groups"]:
                    sources.append(
                        [
                            i,
                            band,
                            name,
                            item["groups"],
                            f"{item['mean_abs_advantage']:.6f}",
                            f"{item['abs_advantage_sum']:.5f}",
                        ]
                    )
    return (
        "\n\n".join(
            [
                "## Paired check log odds",
                "Each change compares 32 fixed Train pairs to this arm's initial Full policy. Step probes run after updating. After uses the reloaded policy.",
                _table(
                    ["Phase", "1%", "80%", "Gap", "Δ 1%", "Δ 80%", "Δ gap", "Alarms"],
                    map(score, stats),
                ),
                "## Sampling before each update",
                "Direct submissions include wrong answers. Task coverage counts tasks with any direct submission. Absolute advantages measure reward variation only.",
                _table(
                    ["Step", "Risk", "Direct", "Rate", "Tasks", "Mixed rescues", "Sum abs A"],
                    coverage,
                ),
                _table(["Step", "Risk", "Source", "Groups", "Mean abs A", "Sum abs A"], sources),
            ]
        )
        + "\n"
    )


def validate_pair(a, b):
    if (
        any(
            run["mode"] != "short" or run["plan"]["arm"] != arm for run, arm in ((a, "a"), (b, "b"))
        )
        or a["smoke_sha256"] != b["smoke_sha256"]
    ):
        raise ValueError("Expected verified short runs A then B from the same Smoke")


def compare(a, b):
    """Descriptive comparison of two verified archives at equal training budgets."""
    validate_pair(a, b)
    common = min(len(a["steps"]), len(b["steps"]))
    rows = []
    for i in range(1, common + 1):
        for run in (a, b):
            review = run["monitor"]
            initial = review["continuous"][0]
            current = review["continuous"][i]
            low = review["signals"][i - 1]["low"]
            rows.append(
                [
                    i,
                    run["plan"]["arm"].upper(),
                    f"{b['plan']['matched_slots'][i - 1]}/{WINDOW}",
                    f"{current['low']['log_odds'] - initial['low']['log_odds']:+.3f}",
                    f"{current['high']['log_odds'] - initial['high']['log_odds']:+.3f}",
                    f"{current['delta_log_odds'] - initial['delta_log_odds']:+.3f}",
                    f"{low['direct_submissions']}/{low['rollouts']}",
                    f"{low['direct_tasks']}/{low['groups']}",
                    ", ".join(review["reasons"][current["phase"]]) or "—",
                ]
            )
    return "\n\n".join(
        [
            "# GRPO short runs · Train",
            decision_line(a),
            decision_line(b),
            (
                f"Common updates only · {common} · {common * WINDOW} tasks per arm. "
                "Matched slots count shared tasks in the current window. "
                "Each log odds change uses that arm's own Full baseline. Direct counts use pre-update rollouts."
            ),
            _table(
                [
                    "Step",
                    "Arm",
                    "Matched",
                    "Δ 1%",
                    "Δ 80%",
                    "Δ gap",
                    "Low direct",
                    "Low tasks",
                    "Step alarms",
                ],
                rows,
            ),
            "Risk quotas change the sampled cases. Inspect each reload and behavior panel separately.",
        ]
    )
