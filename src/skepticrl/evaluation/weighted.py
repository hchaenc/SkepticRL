"""Predeclared, advisory fallback after replay of both trained Dev arms."""

from ..training.grpo_protocol import ROLLOUTS
from ..training.supervision import OPTIONAL_ROUTE_WEIGHT
from .exploration import pilot_criteria

_ARMS = ("full", "selective")


def weighted_protocol():
    """Pre-register the rule separately from the existing GRPO feasibility cutoffs."""
    criteria = pilot_criteria()["minimum_tasks"]
    return {
        "schema": "weighted-sft-fallback-v1",
        "optional_weight": OPTIONAL_ROUTE_WEIGHT,
        "profile": "remaining",
        "population": "deployment",
        "tasks": 450,
        "arms": list(_ARMS),
        "routes": criteria["high_direct_and_checked"],
        "rescue": criteria["high_fault_rescue"],
        "insufficient_coverage": "high_both < routes.minimum or high_fault_both < rescue.minimum",
        "execution_review": "high_fault_rescue < rescue.minimum <= high_fault_both",
        "eligibility": "both arms lack coverage and neither needs execution review",
        "manual_skill_review_required": True,
    }


def _count(measure, expected):
    n = measure["numerator"]
    if type(n) is not int or not 0 <= n <= expected or measure["denominator"] != expected:
        raise ValueError("Unexpected weighted SFT population or count")
    return n


def _coverage(arm, rule):
    deployment = arm["tracks"]["deployment"]
    if (
        deployment["n_tasks"] != rule["tasks"]
        or deployment["n_rollouts"] != rule["tasks"] * ROLLOUTS
    ):
        raise ValueError("Incomplete weighted SFT deployment population")
    high = deployment["signals"]["high"]
    routes, rescue = rule["routes"], rule["rescue"]
    both = _count(high["all"]["direct_and_checked"], routes["eligible"])
    fault_both = _count(high["fault"]["direct_and_checked"], rescue["eligible"])
    rescued = _count(high["fault"]["verification_rescue_rate"], rescue["eligible"])
    if (
        not rescued <= fault_both <= both
        or both - fault_both > routes["eligible"] - rescue["eligible"]
    ):
        raise ValueError("Inconsistent route and rescue counts")
    # Each rescue requires both routes on that very fault. Count coverage
    # independently of success so a failure to execute isn't a fallback trigger.
    return {
        "high_both": both,
        "high_fault_both": fault_both,
        "high_fault_rescue": rescued,
        "insufficient_coverage": both < routes["minimum"] or fault_both < rescue["minimum"],
        "rescue_shortfall_with_coverage": rescued < rescue["minimum"] <= fault_both,
        "core_met": both >= routes["minimum"] and rescued >= rescue["minimum"],
    }


def weighted_decision(design, arms):
    """Use only the in-memory, verified primary pair. Never run or select a model."""
    rule = weighted_protocol()
    if (
        design["backend"] != "vllm"
        or design["profile"] != rule["profile"]
        or design["tasks_by_track"]["deployment"] != rule["tasks"]
        or not all(name in arms for name in _ARMS)
        or any(arms[name]["status"] == "diagnostic_only" for name in _ARMS)
    ):
        return {"status": "diagnostic_only", "eligible": None}
    coverage = {name: _coverage(arms[name], rule) for name in _ARMS}
    if any(row["core_met"] for row in coverage.values()):
        status = "retain_primary"
    elif any(row["rescue_shortfall_with_coverage"] for row in coverage.values()):
        status = "review_execution"
    else:
        status = "review_weighted"
    return {
        "status": status,
        "eligible": status == "review_weighted",
        "coverage": coverage,
        "manual_skill_review_required": True,
    }
