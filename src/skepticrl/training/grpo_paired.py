"""Apply the single paired pilot's stop rules and verify a private archive offline."""

from math import isfinite

from ..env import make
from ..evaluation.comparison_report import _table
from ..scenario import Settings
from . import grpo_continuous as continuous
from . import grpo_monitor as monitor
from . import grpo_paired_metrics as metrics
from . import grpo_pilot as pilot
from . import grpo_short as short
from .grpo_paired_plan import PER_BRANCH, TASKS, UPDATES
from .grpo_paired_rollout import fault_for
from .grpo_pilot import require
from .sampling import plan_cases


def review(panels, curves, rows, steps, final):
    """Replay every alarm first. Decide advancement from raw scores, before rounding."""
    trajectory = pilot.trajectory(curves, steps, final)
    n = len(steps)
    result = short.review(
        panels,
        curves,
        rows,
        n,
        initial=pilot.FULL_TENSORS,
        final=final,
        summarize_window=lambda window: metrics.summarize(window)["by_band"],
    )
    issues = result["reasons"]["after"]
    if curves[f"step_{n}"] != curves["after"]:
        issues.append("reload_scores_changed")
    counts = result["counts"]
    for key in ("recoveries", "valid_refusals"):
        if counts["after"][key] < counts["before"][key] and key not in issues:
            issues.append(key)
    if n == UPDATES:
        start, second, third = (
            continuous.summarize(curves[phase]["rows"])["delta_log_odds"]
            for phase in ("before", "step_2", "step_3")
        )
        if not start < second < third:
            issues.append("gap_order")
    for stat in trajectory:
        stat["midpoint"] = (stat["low"]["log_odds"] + stat["high"]["log_odds"]) / 2
    result["continuous"] = trajectory
    result["decision"] = "HOLD" if any(result["reasons"].values()) else "REVIEW"
    return result


def _check_task(row, case, plan, number, previous):
    cfg = Settings(**case.options)
    require(
        row["risk"] == cfg.risk
        and row["step"] == number
        and row["policy_sha256"] == previous
        and row["rollout_seed"] == plan["seed"]
        and set(row["branches"]) == set(metrics.BRANCHES),
        "Unexpected paired task, seed or stale policy",
    )
    budget = make(**case.options).reset()["budget"]
    for name, fault, weight in zip(
        metrics.BRANCHES, ("clean", fault_for(cfg)), (1 - cfg.risk, cfg.risk), strict=True
    ):
        branch = row["branches"][name]
        require(
            branch["risk"] == cfg.risk and branch["fault"] == fault and branch["weight"] == weight,
            "Incorrect paired risk, world or loss weight",
        )
        metrics.verify_evidence(branch, budget)
    require(
        row["loss_contribution"] == sum(b["loss_contribution"] for b in row["branches"].values()),
        "Inconsistent task loss",
    )


def check_steps(report):
    """The caller has matched the full plan. Reconstruct tasks and branch evidence."""
    plan, rows, steps = report["plan"], report["groups"], report["steps"]
    require(
        1 <= len(steps) <= UPDATES
        and len(rows) == TASKS * len(steps)
        and [r["rl_index"] for r in rows] == plan["indices"][: len(rows)],
        "Incomplete or reordered paired windows",
    )
    require(report["controls"] == {} and report["paired"] == {}, "Unexpected greedy controls")
    cases = plan_cases("rl", len(rows), offset=plan["start_index"])
    previous = pilot.FULL_TENSORS
    for number, step in enumerate(steps, 1):
        window = slice((number - 1) * TASKS, number * TASKS)
        for row, case in zip(rows[window], cases[window], strict=True):
            _check_task(row, case, plan, number, previous)
        expected = metrics.window_summary(rows[window])
        require(all(step[k] == v for k, v in expected.items()), "Paired window mismatch")
        current = step["policy_sha256"]
        changed = previous != current
        require(
            step["reference_sha256"] == pilot.FULL_TENSORS
            and step["adapter_changed"] is changed
            and isfinite(step["grad_norm"])
            and step["grad_norm"] >= 0
            and (step["active_branches"] or (not changed and step["grad_norm"] == 0)),
            "Unexpected paired gradient, reference or update",
        )
        previous = current
    require(report["reloaded_sha256"] == previous, "Reloaded policy mismatch")
    require(report["summary"] == metrics.summarize(rows), "Paired summary mismatch")
    expected_review = review(report["panels"], report.get("continuous"), rows, steps, previous)
    require(report["monitor"] == expected_review, "Paired monitor mismatch")


def decision_line(report):
    result = report["monitor"]
    issues = [
        f"{phase} {', '.join(keys)}" for phase, keys in sorted(result["reasons"].items()) if keys
    ]
    note = " / ".join(issues) or "manual review required before any longer run"
    return f"{result['decision']} · paired · {len(report['steps'])}/{UPDATES} updates · {note}"


def _routes(steps):
    coverage, sources = [], []
    for step in steps:
        for band in ("low", "mid", "high"):
            signal = step["by_band"][band]
            for name in metrics.BRANCHES:
                row = signal["branches"][name]
                label = [step["step"], band, name]
                coverage.append(
                    label
                    + [
                        f"{row['direct_submissions']}/{row['groups'] * PER_BRANCH}",
                        f"{row['direct_tasks']}/{row['groups']}",
                        row["both_routes"],
                        row["mixed_rescues"],
                        f"{row['mean_reward_std']:.5f}" if row["groups"] else "—",
                    ]
                )
                for source, stats in sorted(row["by_source"].items()):
                    if stats["groups"]:
                        sources.append(
                            label
                            + [
                                source,
                                stats["groups"],
                                f"{stats['mean_abs_advantage']:.6f}",
                            ]
                        )
    keys = ["Step", "Risk", "Branch"]
    return [
        "## Exploration before each update",
        (
            "Direct includes incorrect submissions. A rescue requires a checked success "
            "and a failed direct submission in the same four-attempt branch."
        ),
        _table(
            keys
            + ["Direct attempts", "Tasks with direct", "Both routes", "Rescues", "Mean reward SD"],
            coverage,
        ),
        _table(keys + ["Source", "Groups", "Mean absolute advantage"], sources),
    ]


def render(report):
    review = report["monitor"]
    steps = report["steps"]
    means = []
    for step, data in [(s["step"], s) for s in steps] + [("All", report["summary"])]:
        for key in ("weighted", "raw"):
            row = data[key]
            means.append(
                [
                    step,
                    key,
                    f"{row['mean_reward']:.5f}",
                    f"{row['mean_cost']:.3f}",
                    *[f"{row[k]:.2%}" for k in ("success_rate", "check_rate", "direct_rate")],
                ]
            )
    return (
        "\n\n".join(
            [
                "# Paired GRPO · Train pilot from Full 238",
                f"**{decision_line(report)}**",
                (
                    "Each update contains 16 tasks and 128 attempts. Weighted means use advertised "
                    "risk. Raw means give both worlds equal weight. KL and clipping describe rescored tokens."
                ),
                _table(["Step", "Policy", "Reward", "Cost", "Success", "Checked", "Direct"], means),
                _table(
                    [
                        "Step",
                        "Active branches",
                        "Grad norm",
                        "Changed",
                        "Sampled KL",
                        "Outside clip",
                        "Seconds",
                    ],
                    (
                        [
                            s["step"],
                            f"{s['active_branches']}/{2 * TASKS}",
                            f"{s['grad_norm']:.6g}",
                            s["adapter_changed"],
                            s["sampled_kl"],
                            s["outside_clip_fraction"],
                            f"{s['elapsed_seconds']:.1f}",
                        ]
                        for s in steps
                    ),
                ),
                "## Conditional check log odds",
                _table(
                    ["Phase", "1%", "80%", "Midpoint", "Gap", "Reasons"],
                    (
                        [
                            r["phase"],
                            f"{r['low']['log_odds']:+.5f}",
                            f"{r['high']['log_odds']:+.5f}",
                            f"{r['midpoint']:+.5f}",
                            f"{r['delta_log_odds']:+.5f}",
                            ", ".join(review["reasons"].get(r["phase"], [])) or "—",
                        ]
                        for r in review["continuous"]
                    ),
                ),
                monitor.markdown(review).rstrip(),
                *_routes(steps),
            ]
        )
        + "\n"
    )
