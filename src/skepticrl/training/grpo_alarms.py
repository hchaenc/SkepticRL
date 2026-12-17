"""Predeclared checks for one short-run Train window and its post-update probe."""

from math import isclose, isfinite

from . import grpo_signal
from .grpo_continuous import PAIRS
from .grpo_protocol import ROLLOUTS
from .grpo_schedule import WINDOW

_LOW_RISE = 0.5
_HIGH_DROP = 0.5
_GAP_DROP = 0.3
_ABS_TOL = 1e-12


def protocol():
    return {
        "schema": "orders-grpo-alarms-v1",
        "baseline": "before",
        "hold_on_rise_at_least": {"low_log_odds": _LOW_RISE},
        "hold_on_drop_at_least": {"high_log_odds": _HIGH_DROP, "log_odds_gap": _GAP_DROP},
        "hold_on_no_low_direct": True,
        "abs_tol": _ABS_TOL,
    }


def _summary(rows):
    # Include incorrect direct submissions and keep all eight attempts in the denominator.
    direct = sum(r["direct_submissions"] for r in rows)
    n = len(rows) * ROLLOUTS
    return {
        **grpo_signal._slice(rows),
        "rollouts": n,
        "direct_submissions": direct,
        "direct_rate": direct / n if n else None,
        "direct_tasks": sum(r["direct_submissions"] > 0 for r in rows),
    }


def summarize(groups):
    """Attribute rollout signals to their own sampling window, never to earlier steps."""
    if len(groups) != WINDOW:
        raise ValueError(f"Expected {WINDOW} groups in a short window")
    seen = set()
    buckets = {band: [] for band in grpo_signal._BANDS}
    for row in groups:
        grpo_signal._validate_group(row)
        index = row["rl_index"]
        if type(index) is not int or index < 0 or index in seen or row["step"] != groups[0]["step"]:
            raise ValueError("Expected distinct RL indices from one optimizer step")
        seen.add(index)
        buckets[grpo_signal._band(row)].append(row)
    if not buckets["low"]:
        raise ValueError("No low-risk tasks to check direct sampling")
    return {band: _summary(rows) for band, rows in buckets.items()}


def _logits(stats):
    low, high = stats["low"]["log_odds"], stats["high"]["log_odds"]
    gap = stats["delta_log_odds"]
    if (
        stats["pairs"] != PAIRS
        or any(type(x) not in (float, int) or not isfinite(x) for x in (low, high, gap))
        or not isclose(high - low, gap, rel_tol=0.0, abs_tol=_ABS_TOL)
    ):
        raise ValueError("Incomplete or inconsistent continuous log odds")
    return low, high, gap


def _reached(value, limit):
    # Use unrounded log odds. A decimal boundary can differ by ulps on the GPU host and Mac.
    return value >= limit or isclose(value, limit, rel_tol=0.0, abs_tol=_ABS_TOL)


def logit_reasons(before, current):
    low, high, gap = _logits(before)
    new_low, new_high, new_gap = _logits(current)
    issues = []
    if _reached(new_low - low, _LOW_RISE):
        issues.append("low_log_odds_rise")
    if _reached(high - new_high, _HIGH_DROP):
        issues.append("high_log_odds_drop")
    if _reached(gap - new_gap, _GAP_DROP):
        issues.append("log_odds_gap_drop")
    return issues


def reasons(before, current, signal):
    """Compare each updated policy with the original Full and check its rollout window."""
    issues = logit_reasons(before, current)
    groups = signal["low"]["groups"]
    direct = signal["low"]["direct_submissions"]
    if (
        type(groups) is not int
        or not 1 <= groups <= WINDOW
        or type(direct) is not int
        or not 0 <= direct <= groups * ROLLOUTS
    ):
        raise ValueError("Invalid low-risk direct evidence")
    if direct == 0:
        issues.append("no_low_direct")
    return issues
