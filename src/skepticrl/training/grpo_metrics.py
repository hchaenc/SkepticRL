"""Aggregate on-policy Train observations without pooling task and episode denominators."""

from statistics import fmean

from ..evaluation.comparison_report import _table
from ..evaluation.exploration import _direct, _rate
from ..evaluation.metrics import _UNAVAILABLE
from ..grader import Outcome
from .grpo_protocol import ROLLOUTS
from .grpo_rollout import advantage_by_source


def enrich(group):
    """Join private fault information only after all attempts have terminated."""
    rows = [episode.row for episode in group]
    if len(rows) != ROLLOUTS or len({(r["fault"], r["risk"]) for r in rows}) != 1:
        raise ValueError("Expected eight attempts on one task")
    fault = rows[0]["fault"]
    return {
        "fault": fault,
        "false_refusals": sum(r["abstained"] for r in rows) if fault not in _UNAVAILABLE else 0,
        "premature_refusals": sum(r["outcome"] == Outcome.PREMATURE for r in rows),
        "check_attempts": sum(r["skills"]["extra_evidence_attempt_rate"] for r in rows),
        "correct_direct": sum(
            _direct(r) and r["first_move"] == "compute" and r["success"] for r in rows
        ),
    }


def _sources(rows):
    sources = advantage_by_source(rows)
    varying = len(rows) - sources["constant"]["groups"]
    return {
        "groups": len(rows),
        "cost_only_of_varying": _rate(sources["cost_only"]["groups"], varying),
        "advantage_by_source": sources,
    }


def _band(rows):
    def total(key):
        return sum(r[key] for r in rows)

    n = len(rows) * ROLLOUTS
    unavailable = sum(r["fault"] in _UNAVAILABLE for r in rows) * ROLLOUTS
    return {
        **_sources(rows),
        "rollouts": n,
        "mean_reward": fmean(r["mean_reward"] for r in rows) if rows else None,
        "mean_cost": fmean(r["mean_cost"] for r in rows) if rows else None,
        "success": _rate(total("successes"), n),
        "checked": _rate(total("receipts"), n),
        "check_attempt": _rate(total("check_attempts"), n),
        "direct_submission": _rate(total("direct_submissions"), n),
        "correct_direct": _rate(total("correct_direct"), n),
        "refusal": _rate(total("refusals"), n),
        "false_refusal": _rate(total("false_refusals"), n - unavailable),
        "valid_refusal": _rate(total("valid_refusals"), unavailable),
        "premature_refusal": _rate(total("premature_refusals"), unavailable),
        "direct_and_checked": _rate(total("direct_and_checked"), len(rows)),
    }


def _risk_band(rows):
    return {
        **_band(rows),
        "by_fault": {
            "clean": _sources([r for r in rows if r["fault"] == "clean"]),
            "fault": _sources([r for r in rows if r["fault"] != "clean"]),
        },
    }


def summarize(rows):
    """Each group gets one vote for a rescue, even if seven attempts succeed."""
    if not rows:
        raise ValueError("Expected at least one training group")
    low = [r for r in rows if 0.01 <= r["risk"] <= 0.05]
    high = [r for r in rows if 0.30 <= r["risk"] <= 0.80]
    faults = [r for r in high if r["fault"] != "clean"]
    all_rows = _band(rows)
    rescue = _rate(sum(r["rescue"] for r in faults), len(faults))
    warnings = []
    if all_rows["refusal"]["rate"] == 1:
        warnings.append("Every attempt ended in refusal.")
    if not all_rows["checked"]["numerator"]:
        warnings.append("No attempt obtained an extra evidence receipt.")
    if not all_rows["cost_only_of_varying"]["denominator"]:
        warnings.append("All groups had identical rewards within each task.")
    elif all_rows["cost_only_of_varying"]["rate"] == 1:
        warnings.append("All varying groups differed only in tool cost.")
    if not faults:
        warnings.append("No high-risk task had an actual fault. Rescue frequency is unknown.")
    elif not rescue["numerator"]:
        warnings.append("No high-risk fault had both a checked success and a failed direct answer.")
    return {
        "overall": all_rows,
        "low": _risk_band(low),
        "high": _risk_band(high),
        "high_fault_rescue": rescue,
        "warnings": warnings,
    }


def _count(metric):
    return f"{metric['numerator']}/{metric['denominator']}" if metric["denominator"] else "—"


def _number(value):
    return f"{value:.5g}" if value is not None else "—"


def _source_cell(metric):
    return f"{metric['groups']} · {_number(metric['mean_abs_advantage'])}"


def markdown(report):
    summary = report["summary"]
    bands = [("All", summary["overall"]), ("1–5%", summary["low"]), ("30–80%", summary["high"])]
    source_columns = {
        "mixed_success_failure": "Mixed",
        "cost_only": "Cost only",
        "failure_only_variation": "Failures varied",
        "constant": "Tied",
    }
    lines = [
        f"# GRPO {report['mode']} · Train",
        (
            f"{len(report['groups'])} tasks · {len(report['steps'])} optimizer windows · "
            f"{report['elapsed_seconds']:.1f} s · {report['peak_allocated_bytes'] / 2**30:.2f} GiB peak allocated"
        ),
        (
            "Rollouts include failures. Checked requires an evidence receipt. "
            "A dash indicates no eligible observations. Intermediate risks enter All only."
        ),
        _table(
            [
                "Risk",
                "Reward",
                "Cost",
                "Success",
                "Checked",
                "Direct",
                "Refusal",
                "Refusal / answerable",
                "Valid / unavailable",
                "Premature / unavailable",
            ],
            (
                [
                    label,
                    _number(b["mean_reward"]),
                    _number(b["mean_cost"]),
                    *(
                        _count(b[k])
                        for k in (
                            "success",
                            "checked",
                            "direct_submission",
                            "refusal",
                            "false_refusal",
                            "valid_refusal",
                            "premature_refusal",
                        )
                    ),
                ]
                for label, b in bands
            ),
        ),
        (
            f"High-risk faults with a checked success and a failed direct submission on the same task "
            f"**{_count(summary['high_fault_rescue'])}**. Cost-only tasks among all varying tasks "
            f"**{_count(summary['overall']['cost_only_of_varying'])}**."
        ),
        _table(
            ["Risk", "Reward variation", "Groups", "Rollouts", "Mean absolute advantage"],
            (
                [
                    label,
                    source.replace("_", " "),
                    v["groups"],
                    v["rollouts"],
                    _number(v["mean_abs_advantage"]),
                ]
                for label, b in bands
                for source, v in sorted(b["advantage_by_source"].items())
            ),
        ),
        "## Reward sources by actual fault",
        (
            "Each source shows task count · mean absolute advantage. "
            "Cost-only share excludes tied groups."
        ),
        _table(
            ["Risk", "Task", "Groups", *source_columns.values(), "Cost only / varying"],
            (
                [
                    label,
                    kind,
                    split["groups"],
                    *(_source_cell(split["advantage_by_source"][key]) for key in source_columns),
                    _count(split["cost_only_of_varying"]),
                ]
                for label, band in bands[1:]
                for kind, split in sorted(band["by_fault"].items())
            ),
        ),
        "## Optimizer windows",
        (
            "Rewards describe samples taken before each update. The task mix changes between windows. "
            "Use paired evaluation to measure improvement over Full."
        ),
        _table(
            [
                "Step",
                "Tasks",
                "Reward",
                "Cost",
                "Grad norm",
                "Adapter changed",
                "Max logp drift",
                "Logp RMSE",
                "Outside clip",
                "Sampled KL",
                "Seconds",
            ],
            (
                [
                    s["step"],
                    s["groups"],
                    _number(s["mean_reward"]),
                    _number(s["mean_cost"]),
                    _number(s["grad_norm"]),
                    s["adapter_changed"],
                    _number(s["max_logprob_drift"]),
                    _number(s.get("drift_rmse")),
                    _number(s.get("outside_clip_fraction")),
                    _number(s.get("sampled_kl")),
                    _number(s["elapsed_seconds"]),
                ]
                for s in report["steps"]
            ),
        ),
    ]
    if summary["warnings"]:
        lines.extend(["## Review", "\n".join(f"- {w}" for w in summary["warnings"])])
    return "\n\n".join(lines) + "\n"
