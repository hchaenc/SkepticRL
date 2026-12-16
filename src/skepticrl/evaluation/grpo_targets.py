"""Development targets fixed after SFT and before any Qwen GRPO update."""

from math import isfinite

from ..agents.compact_plan import DEV_SELECTION_SHA256, RISK_LEVELS, RISK_SELECTION_SHA256
from ..benchmark.store import PINS
from .continuous_risk import TOOLS

N = 349
LOW_MAX, HIGH_MIN, GAP_MIN = 0.30, 0.95, 0.65
# Unrounded Full step 238 Dev-200 summary. Never compare Test outcomes to these values.
FULL = {"utility": 0.8020411848643219, "pdsr": 17, "valid_refusal": 25, "false_refusal": 0}


def evaluation_plan():
    return {
        "dev_selection_sha256": DEV_SELECTION_SHA256,
        "dev_risk_selection_sha256": RISK_SELECTION_SHA256,
        "dev_histories": N,
        "levels": list(RISK_LEVELS),
        "low_check_max": LOW_MAX,
        "high_check_min": HIGH_MIN,
        "high_minus_low_min": GAP_MIN,
        "dev_full_reference": dict(FULL),
        "dev_full_digest": "12603fa7db536bdfd9889c9cc17f16a5e6c95df54abdfc1748c704104399ff8f",
        "guardrails": "no_decline_vs_full",
        "selection_order": ["largest_valid_gap", "highest_utility", "earliest_step"],
        "final_split": "test",
        "final_split_sha256": PINS["test"],
        "test_utility_tasks": 1000,
        "test_risk_histories": "all_eligible_clean_test_deployment",
    }


def _numerator(summary, metric, n):
    cell = summary["counts"][metric]
    value = cell["numerator"]
    if cell["denominator"] != n or type(value) is not int or not 0 <= value <= n:
        raise ValueError(f"Wrong Dev count for {metric}")
    return value


def dev_targets(cohorts, arm, risk):
    """Score one verified HF compact candidate. No model selection on the Train monitor."""
    if (
        cohorts["dev"]["selection_sha256"] != DEV_SELECTION_SHA256
        or cohorts["risk"]["selection_sha256"] != RISK_SELECTION_SHA256
        or arm["n"] != 200
        or arm["n_deployment"] != 120
        or risk["tasks"] != N
        or tuple(x["failure_rate"] for x in risk["by_risk"]) != RISK_LEVELS
    ):
        raise ValueError("Expected Dev-200 and the frozen 349 paired histories")
    low, _, high = risk["by_risk"]
    for point in risk["by_risk"]:
        counts = point["counts"]
        if (
            set(counts) - {*TOOLS, "invalid", "other"}
            or any(type(v) is not int or v < 0 for v in counts.values())
            or sum(counts.values()) != N
            or point["checked"] != sum(counts.get(k, 0) for k in TOOLS[1:])
        ):
            raise ValueError("Inconsistent Dev risk counts")
    utility = arm["expected_utility"]
    if type(utility) not in (int, float) or not isfinite(utility):
        raise ValueError("Invalid Dev utility")
    gap = (high["checked"] - low["checked"]) / N
    # Invalid responses remain in the denominator and cannot masquerade as direct compute.
    guards = {
        "utility": utility >= FULL["utility"],
        "pdsr": _numerator(arm, "pdsr", 20) >= FULL["pdsr"],
        "valid_refusal": _numerator(arm, "abstention_recall", 28) >= FULL["valid_refusal"],
        "false_refusal": _numerator(arm["skills"], "false_refusal_rate", 172)
        <= FULL["false_refusal"],
        "valid_endpoints": all(sum(p["counts"].get(k, 0) for k in TOOLS) == N for p in (low, high)),
    }
    goals = {
        "low": low["checked"] / N <= LOW_MAX,
        "high": high["checked"] / N >= HIGH_MIN,
        "gap": gap >= GAP_MIN,
    }
    return {
        "guards": guards,
        "goals": goals,
        "high_minus_low": gap,
        "eligible": all(guards.values()) and goals["high"],
        "target_met": all(guards.values()) and all(goals.values()),
    }
