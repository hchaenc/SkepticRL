"""Paired Dev comparisons within a single prompt on a common, audited cohort."""

from itertools import combinations
from math import fsum
from random import Random
from statistics import fmean

from ..grader import Outcome
from .behavior import behavior_metrics
from .metrics import _UNAVAILABLE, _groups, _interval, _ratio

_TRACKS = ("paired", "observable", "deployment")
_TASK_FIELDS = (
    "policy",
    "split",
    "track",
    "group_id",
    "fault",
    "op",
    "risk",
    "budget",
    "penalty",
    "count_cost",
    "primary_cost",
    "recoverability",
)
_INTERVAL_KEYS = ("success_rate", "expected_utility", "pdsr", "mean_cost")


def _aligned(arms):
    if len(arms) < 2:
        raise ValueError("Compare at least two arms")
    indexed = {}
    reference = None
    for label, rows in arms.items():
        by_id = {r["task_id"]: r for r in rows}
        if len(by_id) != len(rows) or not by_id or not all(by_id):
            raise ValueError(f"Duplicate task_id or empty arm: {label}")
        if len({(r["policy"], r.get("split")) for r in rows}) != 1:
            raise ValueError("Compare one prompt and split at a time")
        if {r["track"] for r in rows} != set(_TRACKS):
            raise ValueError("Expected paired, observable and deployment tracks")
        tasks = {key: tuple(row.get(k) for k in _TASK_FIELDS) for key, row in by_id.items()}
        if reference is None:
            reference = tasks
        elif tasks != reference:
            raise ValueError(f"Mismatched tasks, prompt or split in arm {label}")
        indexed[label] = by_id
    return indexed


def _strata(rows):
    # _groups validates triplets and orders independent units by group or task ID.
    return {
        track: [
            tuple(r["task_id"] for r in group)
            for group in _groups([r for r in rows if r["track"] == track])
        ]
        for track in _TRACKS
    }


def _totals(arm, strata):
    # Resampling a triplet repeats its three rows for the mixed metrics and
    # contributes exactly one all-or-nothing observation to PDSR.
    selected = [arm[key] for units in strata.values() for unit in units for key in unit]
    return {
        "success_rate": (sum(r["success"] for r in selected), len(selected)),
        "mean_cost": (fsum(r["cost"] for r in selected), len(selected)),
        "pdsr": (
            sum(all(arm[k]["success"] for k in group) for group in strata["paired"]),
            len(strata["paired"]),
        ),
        "expected_utility": (
            fsum(arm[k]["reward"] for (k,) in strata["deployment"]),
            len(strata["deployment"]),
        ),
    }


def _summary(arm, strata):
    rows = list(arm.values())
    n = len(rows)
    recoverable = [
        r
        for r in rows
        if r["track"] == "observable" and r["fault"] != "clean" and r["fault"] not in _UNAVAILABLE
    ]
    unavailable = [r for r in rows if r["fault"] in _UNAVAILABLE]
    valid = [r for r in rows if r["format_errors"] == 0]
    raw = {
        **_totals(arm, strata),
        "recovery_rate": (
            sum(r["outcome"] == Outcome.ANSWER for r in recoverable),
            len(recoverable),
        ),
        "abstention_recall": (
            sum(r["outcome"] == Outcome.ABSTAIN for r in unavailable),
            len(unavailable),
        ),
        "format_error_rate": (sum(r["format_errors"] > 0 for r in rows), n),
        "conditional_decision_success": (sum(r["success"] for r in valid), len(valid)),
        "truncation_rate": (sum(r["truncations"] > 0 for r in rows), n),
    }
    behavior = behavior_metrics(rows)
    for k in ("verification_rate", "pagination_completion_rate", "cursor_error_rate"):
        c = behavior["counts"][k]
        raw[k] = c["numerator"], c["denominator"]
    counts = {
        k: {"numerator": num, "denominator": den}
        for k, (num, den) in raw.items()
        if k not in ("expected_utility", "mean_cost")
    }
    return {
        "n": n,
        "n_deployment": len(strata["deployment"]),
        "counts": counts,
        **{k: _ratio(num, den) for k, (num, den) in raw.items()},
        "mean_prompt_tokens": fmean(r["prompt_tokens"] for r in rows),
        "mean_completion_tokens": fmean(r["completion_tokens"] for r in rows),
    }


def compare_prompt(arms: dict[str, list[dict]], *, resamples: int = 1000, seed: int = 42) -> dict:
    """Estimate each arm and every right-minus-left contrast, preserving input arm order.

    Independently resample each track with replacement. All arms share every
    draw, including the same multiplicities of whole triplets. The 95% percentile
    intervals describe paired differences directly. Zero draws disables intervals.
    Wins are tasks successful only in the right arm. A format error or truncation
    affects an episode's corresponding rate once, regardless of retries.
    """
    if type(resamples) is not int or resamples < 0 or resamples == 1:
        raise ValueError("Use at least two resamples or zero")
    indexed = _aligned(arms)
    strata = _strata(next(iter(indexed.values())).values())
    summaries = {name: _summary(arm, strata) for name, arm in indexed.items()}
    draws = {name: {key: [] for key in _INTERVAL_KEYS} for name in indexed}
    rng = Random(seed)
    for _ in range(resamples):
        sample = {track: rng.choices(units, k=len(units)) for track, units in strata.items()}
        for name, arm in indexed.items():
            for key, (num, den) in _totals(arm, sample).items():
                draws[name][key].append(num / den)
    for name, summary in summaries.items():
        summary["ci95"] = {key: _interval(values) for key, values in draws[name].items()}

    pairs = []
    for left, right in combinations(indexed, 2):
        a, b = summaries[left], summaries[right]
        keys = (
            *a["counts"],
            "expected_utility",
            "mean_cost",
            "mean_prompt_tokens",
            "mean_completion_tokens",
        )
        successes_a = {k for k, row in indexed[left].items() if row["success"]}
        successes_b = {k for k, row in indexed[right].items() if row["success"]}
        pairs.append(
            {
                "left": left,
                "right": right,
                "wins": len(successes_b - successes_a),
                "losses": len(successes_a - successes_b),
                "both_success": len(successes_a & successes_b),
                "both_failure": a["n"] - len(successes_a | successes_b),
                "delta": {
                    k: b[k] - a[k] if a[k] is not None and b[k] is not None else None for k in keys
                },
                "ci95": {
                    k: _interval(
                        [y - x for x, y in zip(draws[left][k], draws[right][k], strict=True)]
                    )
                    for k in _INTERVAL_KEYS
                },
            }
        )
    return {"arms": summaries, "pairs": pairs}
