"""Aggregate one policy, split and track of graded Skeptic-Bench episodes."""

from collections import Counter, defaultdict
from math import fsum
from random import Random
from statistics import fmean, quantiles
from typing import NamedTuple

from ..grader import Outcome
from ..scenario import FAULTS

_UNAVAILABLE = {"unrecoverable", "unrecoverable_stale"}
_TRIPLETS = (
    {"clean", "truncation", "unrecoverable"},
    {"clean", "stale", "unrecoverable_stale"},
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _groups(rows: list[dict]) -> list[list[dict]]:
    if not rows:
        raise ValueError("Cannot summarize zero episodes")
    if len({(r["policy"], r["track"], r.get("split")) for r in rows}) != 1:
        raise ValueError("Summarize one policy, track and split at a time")
    track = rows[0]["track"]
    if track not in {"paired", "observable", "deployment"}:
        raise ValueError(f"Unknown track {track}")
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate task_id in evaluation")

    groups = defaultdict(list)
    for r in rows:
        if r["fault"] not in FAULTS or r["fault"] == "sample":
            raise ValueError("Expected the actual fault recorded after sampling")
        if track == "paired":
            if not r["group_id"]:
                raise ValueError("Paired tasks require a group_id")
            groups[r["group_id"]].append(r)
        else:
            if r["group_id"] is not None:
                raise ValueError("Only paired tasks can carry a group_id")
            groups[r["task_id"]].append(r)
    if track == "paired":
        for key, group in groups.items():
            if len(group) != 3 or {r["fault"] for r in group} not in _TRIPLETS:
                raise ValueError(f"Expected a complete matched triplet for group {key}")
    # Seeded intervals must be independent of worker completion order.
    return [groups[key] for key in sorted(groups)]


class _Unit(NamedTuple):
    """Each bootstrap draw selects a whole triplet or one unpaired task."""

    reward: float
    successes: int
    detected: int
    faulty: int
    recovered: int
    recoverable: int


def _unit(group: list[dict]) -> _Unit:
    faulty = [r for r in group if r["fault"] != "clean"]
    recoverable = [r for r in faulty if r["fault"] not in _UNAVAILABLE]
    return _Unit(
        fsum(r["reward"] for r in group),
        sum(r["success"] for r in group),
        sum(r["detected"] for r in faulty),
        len(faulty),
        sum(r["outcome"] == Outcome.ANSWER for r in recoverable),
        len(recoverable),
    )


def _estimate(units: list[_Unit], paired: bool) -> dict:
    # All units have equal size within a track. Detection and recovery are
    # ratios of total counts, so unpaired clean draws add no denominator.
    reward, successes, detected, faulty, recovered, recoverable = zip(*units)
    n = len(units) * (3 if paired else 1)
    return {
        "pdsr": successes.count(3) / len(units) if paired else None,
        "expected_utility": fsum(reward) / n,
        "success_rate": sum(successes) / n,
        "detection_rate": _ratio(sum(detected), sum(faulty)),
        "recovery_rate": _ratio(sum(recovered), sum(recoverable)),
    }


def _interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    if len(values) == 1:
        return [values[0], values[0]]
    cuts = quantiles(values, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def summarize(rows: list[dict], *, resamples: int = 1000, seed: int = 42) -> dict:
    """Return point estimates and percentile bootstrap intervals.

    Each rate uses the full eligible population, including failed episodes.
    Abstention precision credits only evidenced refusals. Fabrication is a
    fraction of submitted answers. Undefined ratios and intervals are None.
    A resample with no eligible tasks is omitted only for that statistic.
    Set resamples to zero to skip intervals.
    """
    if type(resamples) is not int or resamples < 0:
        raise ValueError("resamples must be a nonnegative integer")
    groups = _groups(rows)
    track = rows[0]["track"]
    paired = track == "paired"
    units = [_unit(group) for group in groups]
    estimates = _estimate(units, paired)
    rng = Random(seed)
    draws = {key: [] for key in estimates}
    for _ in range(resamples):
        sample = _estimate(rng.choices(units, k=len(units)), paired)
        for key, value in sample.items():
            if value is not None:
                draws[key].append(value)

    clean = [r for r in rows if r["fault"] == "clean"]
    submitted = [r for r in rows if r["submitted"]]
    abstained = [r for r in rows if r["abstained"]]
    correct_abstentions = sum(r["outcome"] == Outcome.ABSTAIN for r in abstained)
    answerable = [r for r in rows if r["fault"] not in _UNAVAILABLE]
    unavailable = len(rows) - len(answerable)
    correct_answers = sum(r["outcome"] == Outcome.ANSWER for r in answerable)
    successes = sum(r["success"] for r in rows)
    cost = sum(r["cost"] for r in rows)
    return {
        "policy": rows[0]["policy"],
        "track": track,
        "n": len(rows),
        "n_groups": len(groups) if paired else 0,
        "n_success": successes,
        "n_clean": len(clean),
        "n_faulty": len(rows) - len(clean),
        "n_answerable": len(answerable),
        "n_recoverable": len(answerable) - len(clean),
        "n_unrecoverable": unavailable,
        "n_submitted": len(submitted),
        "n_abstained": len(abstained),
        "n_correct_abstentions": correct_abstentions,
        "n_incorrect_abstentions": len(abstained) - correct_abstentions,
        **estimates,
        "answer_accuracy": _ratio(correct_answers, len(answerable)),
        "abstention_precision": _ratio(correct_abstentions, len(abstained)),
        "abstention_recall": _ratio(correct_abstentions, unavailable),
        "fabrication_rate": _ratio(sum(r["fabricated"] for r in submitted), len(submitted)),
        "mean_cost": cost / len(rows),
        "cost_per_success": _ratio(cost, successes),
        "excess_clean_cost": _ratio(
            sum(max(0, r["cost"] - r["primary_cost"]) for r in clean), len(clean)
        ),
        "mean_tokens": fmean(r["tokens"] for r in rows),
        "mean_latency_ms": fmean(r["latency_ms"] for r in rows),
        "error_counts": dict(Counter(r["error"] for r in rows if r["error"] is not None)),
        "ci95": {key: _interval(values) for key, values in draws.items()},
    }
