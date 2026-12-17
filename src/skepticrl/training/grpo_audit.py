"""Reproduce a Train-only diagnostic from sealed Smoke and Pilot archives."""

from ..benchmark.store import digest, encode
from . import grpo_monitor as monitor
from . import grpo_pilot as pilot
from .grpo_break_even import summarize_break_even, training_margins
from .grpo_signal import summarize_signal


def compare_guards(verified):
    """Evaluate each observed checkpoint independently. Never invent an early stop."""
    counts = verified["counts"]
    alarms = {k: monitor.reasons(counts["before"], counts[k]) for k in ("mid", "after")}
    return {
        "recorded_decision": verified["decision"],
        "recorded_reasons": verified["reasons"],
        "under_v2": {
            "reasons": alarms,
            "decision": "HOLD" if any(alarms.values()) else "REVIEW",
            "would_stop_at_update": monitor.MIDPOINT if alarms["mid"] else None,
        },
        "greedy": counts,
        "continuous": verified.get("continuous"),
    }


def audit(root, smoke):
    """Publish aggregates only. Integrity, preflight, original rules and reload are checked first."""
    report = pilot.check(root, smoke=smoke)
    pilot.require(report["mode"] == "pilot", "Audit needs a completed Pilot")
    groups = report["groups"]
    steps = report["steps"]
    legacy = report["plan"]["monitor"]["schema"] == "orders-grpo-monitor-v1"
    return {
        "schema": "orders-grpo-audit-v1",
        "source_sha256": digest(encode(report)),
        "retrospective": legacy,
        "guard_comparison": compare_guards(report["monitor"]),
        "signal": summarize_signal(report),
        "paired_controls": report["paired"],
        # The fixed-route sensitivity calculation is specific to the original
        # clean switches. It has no role in decisions about a new policy.
        "scripted_training": training_margins(report),
        "scripted_break_even": summarize_break_even(report) if legacy else None,
        "training": {
            "updates": len(steps),
            "changed_updates": sum(s["adapter_changed"] for s in steps),
            "rollouts": sum(s["rollouts"] for s in steps),
            "successes": sum(r["successes"] for r in groups),
            "checks": sum(r["receipts"] for r in groups),
            "format_errors": sum(r["format_errors"] for r in groups),
            "outside_clip": sum(r["outside_clip"] for r in groups),
            "scored_tokens": sum(r["scored_tokens"] for r in groups),
            "sampled_kl_before_updates": [s["sampled_kl"] for s in steps],
            "training_seconds": report["training_seconds"],
            "elapsed_seconds": report["elapsed_seconds"],
        },
    }
