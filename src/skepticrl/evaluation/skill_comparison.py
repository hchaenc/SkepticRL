"""Paired skill contrasts on aligned, replayed episodes."""

from itertools import combinations
from math import comb
from random import Random
from typing import NamedTuple

from .comparison import _aligned, _strata
from .metrics import _interval, _ratio
from .skills import _episode_flags

PRIMARY_SKILLS = ("conflict_recovery_rate", "missing_records_recall", "false_refusal_rate")
_SHARED = "shared_unfinished_replica_rate"
SECONDARY_SKILLS = (
    "freshness_check_rate",
    "pagination_completion_rate",
    "unfinished_replica_rate",
    "clean_success_rate",
    "eligible_cursor_error_rate",
    "replica_read_rate",
    _SHARED,
)
_CONDITIONAL = {
    "pagination_completion_rate",
    "unfinished_replica_rate",
    "eligible_cursor_error_rate",
}


class _Rate(NamedTuple):
    events: frozenset[str]
    eligible: frozenset[str]

    def counts(self):
        return {"numerator": len(self.events), "denominator": len(self.eligible)}


def _rates(arm):
    flags = {task: _episode_flags(row) for task, row in arm.items()}
    return {
        key: _Rate(
            frozenset(task for task, f in flags.items() if f[key]),
            frozenset(task for task, f in flags.items() if f[key] is not None),
        )
        for key in (*PRIMARY_SKILLS, *SECONDARY_SKILLS)
        if key != _SHARED
    }


def _paired_rates(left, right):
    rates = {key: (left[key], right[key]) for key in left}
    a, b = rates["unfinished_replica_rate"]
    shared = a.eligible & b.eligible
    rates[_SHARED] = _Rate(a.events & shared, shared), _Rate(b.events & shared, shared)
    return rates


def _bootstrap(pairs, strata, resamples, seed):
    # Store each distinct arm rate once, even if used in several comparisons.
    draws = {rate: [] for rates in pairs.values() for pair in rates.values() for rate in pair}
    tasks = [task for units in strata.values() for unit in units for task in unit]
    rng = Random(seed)
    for _ in range(resamples):
        weights = dict.fromkeys(tasks, 0)
        for units in strata.values():
            for unit in rng.choices(units, k=len(units)):
                for task in unit:
                    weights[task] += 1
        for rate, values in draws.items():
            num = sum(map(weights.__getitem__, rate.events))
            den = sum(map(weights.__getitem__, rate.eligible))
            values.append(_ratio(num, den))
    return draws


def _mcnemar(left_only, right_only):
    """Exact two-sided binomial tail, including p=1 when all pairs agree."""
    n = left_only + right_only
    tail = sum(comb(n, i) for i in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def _contrast(key, left, right, draws, triplets):
    delta = None
    if left.eligible and right.eligible:
        delta = len(right.events) / len(right.eligible) - len(left.events) / len(left.eligible)
    diffs = [
        b - a
        for a, b in zip(draws[left], draws[right], strict=True)
        if a is not None and b is not None
    ]
    left_only = right_only = p = None
    if key not in _CONDITIONAL:
        if left.eligible != right.eligible:
            raise ValueError(f"Mismatched eligibility for {key}")
        left_only = len(left.events - right.events)
        right_only = len(right.events - left.events)
        repeated = any(len(left.eligible.intersection(group)) > 1 for group in triplets)
        if key != _SHARED and left.eligible and not repeated:
            p = _mcnemar(left_only, right_only)
    return {
        "left": left.counts(),
        "right": right.counts(),
        "delta": delta,
        "ci95": _interval(diffs) if len(diffs) >= 2 else None,
        "valid_draws": len(diffs),
        "left_only": left_only,
        "right_only": right_only,
        "mcnemar_p": p,
    }


def compare_skills(
    arms: dict[str, list[dict]], *, resamples: int = 1000, seed: int = 42
) -> list[dict]:
    """Return right-minus-left contrasts in input order using shared stratified draws.

    Whole triplets stay together. Each contrast omits draws with either denominator
    empty. Discordances count events, including adverse events, on common tasks.
    Shared replica opportunities depend on both arms' behavior. Exact McNemar
    p-values are exploratory and unadjusted, restricted to fixed populations
    contributing at most one eligible task per independent unit.
    """
    if type(resamples) is not int or resamples < 0 or resamples == 1:
        raise ValueError("Use at least two resamples or zero")
    if len(arms) == 1:
        return []
    indexed = _aligned(arms, across_policies=True)
    strata = _strata(next(iter(indexed.values())).values())
    rates = {label: _rates(arm) for label, arm in indexed.items()}
    pairs = {
        (left, right): _paired_rates(rates[left], rates[right])
        for left, right in combinations(rates, 2)
    }
    draws = _bootstrap(pairs, strata, resamples, seed)
    return [
        {
            "left": left,
            "right": right,
            "metrics": {
                key: _contrast(key, a, b, draws, strata["paired"]) for key, (a, b) in pair.items()
            },
        }
        for (left, right), pair in pairs.items()
    ]
