"""Paired changes in conditional tool preferences on the fixed Train histories."""

from random import Random
from statistics import fmean

from ..evaluation.metrics import _interval
from ..evaluation.risk_response import RESAMPLES, SEED
from . import grpo_continuous as continuous


def protocol():
    return {
        "pairs": continuous.PAIRS,
        "resamples": RESAMPLES,
        "seed": SEED,
        "unit": "history",
        "method": "paired_percentile",
    }


def _subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def _values(stats, metric):
    # summarize has verified the canonical low/high order of every history.
    low = [s[metric] for s in stats[::2]]
    high = [s[metric] for s in stats[1::2]]
    return {"low": low, "high": high, "gap": _subtract(high, low)}


def summarize(full_rows, pilot_rows):
    """Pilot minus Full, resampling whole histories jointly across levels and arms.

    Intervals describe case variation on this panel, conditional on the two
    fitted policies. They do not measure variability across training runs.
    """
    arms = {"full": full_rows, "pilot": pilot_rows}
    summary = {arm: continuous.summarize(rows) for arm, rows in arms.items()}
    stats = {arm: [continuous._stats(r["scores"]) for r in rows] for arm, rows in arms.items()}
    n = continuous.PAIRS
    rng = Random(SEED)
    draws = [rng.choices(range(n), k=n) for _ in range(RESAMPLES)]

    def interval(values):
        return _interval([fmean(values[i] for i in draw) for draw in draws])

    change = {level: {} for level in ("low", "high", "gap")}
    gap_ci95 = {arm: {} for arm in arms}
    for metric in ("p_check", "log_odds"):
        values = {arm: _values(rows, metric) for arm, rows in stats.items()}
        for arm in arms:
            gap_ci95[arm][metric] = interval(values[arm]["gap"])
        for level, effects in change.items():
            delta = _subtract(values["pilot"][level], values["full"][level])
            effects[metric] = {"mean": fmean(delta), "ci95": interval(delta)}

    return {
        **summary,
        "change": change,
        "gap_ci95": gap_ci95,
        "bootstrap": protocol(),
    }
