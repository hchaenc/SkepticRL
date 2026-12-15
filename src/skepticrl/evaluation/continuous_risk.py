"""Continuous, teacher-forced tool-name preference at fixed paired decision points."""

from math import exp, fsum, log
from random import Random
from statistics import fmean, median

from ..scenario import RISK_GRID
from .metrics import _interval
from .risk_response import HIGH, LOW, RESAMPLES, SEED

TOOLS = ("compute", "count_orders", "query_replica", "get_metadata")


def score_tools(scores):
    """Sum the token log probabilities of each name, given a common call prefix.

    The caller verifies the token IDs and positions against each rendered request.
    The returned probabilities are raw masses, without conditioning on the four names.
    """
    if not isinstance(scores, dict) or scores.keys() != set(TOOLS):
        raise ValueError("Expected exactly four tool names")
    totals = {}
    for tool in TOOLS:
        tokens = scores[tool]
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(type(v) in (float, int) and -100_000 < v <= 0 for v in tokens)
        ):
            raise ValueError(f"Invalid token log probabilities for {tool}")
        totals[tool] = fsum(tokens)

    # Shift before exponentiating. Even if the raw masses all underflow, the
    # difference between logsumexp(checks) and log p(compute) is still defined.
    checks = [totals[t] for t in TOOLS[1:]]
    peak = max(checks)
    odds = (peak - totals["compute"]) + log(fsum(exp(v - peak) for v in checks))
    probs = {tool: exp(value) for tool, value in totals.items()}
    return {
        "log_odds": odds,
        "mass": fsum(probs.values()),
        "log_probs": totals,
        "probabilities": probs,
    }


def _summary(risk, rows):
    masses = [r["mass"] for r in rows]
    return {
        "failure_rate": risk,
        "mean_log_odds": fmean(r["log_odds"] for r in rows),
        "mean_mass": fmean(masses),
        "min_mass": min(masses),
        "mass_above_one": sum(m > 1 for m in masses),
        "mean_probabilities": {
            tool: fmean(r["probabilities"][tool] for r in rows) for tool in TOOLS
        },
    }


def continuous_response(task_ids, observations, risks):
    """Aggregate complete task panels. Match the greedy contrast and paired draws."""
    risks = tuple(risks)
    if risks not in (RISK_GRID, (LOW, HIGH)):
        raise ValueError("Expected the frozen full grid or both endpoints")
    tasks = list(task_ids)
    panel = {key: {} for key in tasks}
    if not tasks or len(panel) != len(tasks):
        raise ValueError("Expected distinct paired risk tasks")
    for key, risk, scores in observations:
        if key not in panel or risk not in risks:
            raise ValueError("Unexpected continuous risk observation")
        if risk in panel[key]:
            raise ValueError("Duplicate continuous risk observation")
        panel[key][risk] = score_tools(scores)
    if any(len(row) != len(risks) for row in panel.values()):
        raise ValueError("Incomplete continuous risk grid")

    n = len(tasks)
    delta = [row[HIGH]["log_odds"] - row[LOW]["log_odds"] for row in panel.values()]
    rng = Random(SEED)
    samples = [fmean(rng.choices(delta, k=n)) for _ in range(RESAMPLES)]
    return {
        "tasks": n,
        "by_risk": [_summary(r, [row[r] for row in panel.values()]) for r in risks],
        "high_minus_low": fmean(delta),
        "ci95": _interval(samples),
        "median_delta": median(delta),
        "positive": sum(d > 0 for d in delta),
        "negative": sum(d < 0 for d in delta),
        "ties": delta.count(0),
    }
