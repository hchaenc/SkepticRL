"""4D.3 tests on synthetic first decisions. No model weights or task data."""

import json
from math import log
from random import Random
from statistics import fmean, quantiles

import pytest

from skepticrl.agents.compact_plan import RISK_LEVELS
from skepticrl.evaluation.continuous_risk import TOOLS
from skepticrl.evaluation.decision_response import analyze, render


def _row(split, index, risk, *, outcome="compute", ratio=1):
    # Conditional P(check)=ratio/(1+ratio) while the four names have raw mass < 1.
    return {
        "task_id": f"private-{split}-{index}",
        "split": split,
        "risk": risk,
        "source_risk": risk,
        "pages": 1,
        "clean": True,
        "natural": split != "dev",
        "paired": split == "dev",
        "teacher": "compute",
        "outcome": outcome,
        "scores": dict(
            zip(TOOLS, map(log, [0.0625, 0.03125 * ratio, 0.015625 * ratio, 0.015625 * ratio]))
        ),
    }


def _arms():
    sft = [
        _row(split, i, 0.01 if i < low else 0.8)
        for split, n, low in [("train", 1291, 111), ("validation", 67, 7)]
        for i in range(n)
    ]
    sft[0]["outcome"] = "count_orders"
    sft[1].update(teacher="query_replica", outcome="count_orders")
    sft[2]["outcome"] = "other"
    sft[3]["teacher"] = "count_orders"
    seen = {r["task_id"] for r in sft[:51] + sft[111:606]}
    dev = [
        _row("dev", i, risk, ratio=(1, 2, 4)[j], outcome=("compute", "compute", "count_orders")[j])
        for i in range(349)
        for j, risk in enumerate(RISK_LEVELS)
    ]
    weighted = [r.copy() for r in sft]
    weighted[0]["outcome"] = "compute"
    weighted[1]["outcome"] = "invalid"
    weighted[2]["outcome"] = "invalid"
    # Co-vary the high and low scores on the *same* histories. Correct pairing cancels
    # the common shift; the remaining increase in G occurs on even histories only.
    for i in range(349):
        shift = 2 if i % 3 else 1
        for j, risk in enumerate(RISK_LEVELS):
            ratio = shift * (1, 2, 4 if i % 2 else 6)[j]
            outcome = (
                "invalid"
                if i == 0 and j == 0
                else "compute"
                if i == 1 and j == 2
                else dev[3 * i + j]["outcome"]
            )
            weighted.append(_row("dev", i, risk, ratio=ratio, outcome=outcome))
    return {"full": sft + dev, "continued_full": sft + dev, "decision_weighted": weighted}, seen


def test_fit_raw_name_nll_and_route_changes_keep_invalids():
    rows, seen = _arms()
    result = analyze(rows, seen)
    fit = result["fit"]["full"]
    assert fit["train"]["n"] == 1291 and fit["validation"]["n"] == 67
    assert fit["not_revisited_1pct"]["n"] == 60 and fit["validation_1pct"]["n"] == 7
    cell = fit["revisited_1pct"]
    assert cell["n"] == 51 and cell["teacher_checked"] == 2
    assert cell["binary_match"] == 48 and cell["exact_match"] == 47
    assert cell["extra"] == cell["missed"] == cell["other"] == 1
    assert cell["mean_p_check"] == pytest.approx(0.5)
    assert cell["teacher_name_nll"] == pytest.approx((49 * log(16) + log(64) + log(32)) / 51)
    assert result["contrasts"][0]["fit"]["revisited_1pct"] == {"corrected": 1, "new_errors": 1}
    md = render(result)
    assert "Weighted − Continued Full" in md and "Validation 1%" in md and "95%" in md
    assert "private-" not in json.dumps(result, allow_nan=False) + md


def test_paired_intervals_share_history_draws_and_greedy_requires_valid_receipt():
    result = analyze(*_arms())
    weighted = result["risk"]["decision_weighted"]
    assert weighted["flips"] == {
        "direct_to_check": 347,
        "check_to_direct": 0,
        "invalid_or_other": 1,
    }
    assert weighted["high_only"] == 348 and weighted["by_risk"][0]["counts"]["invalid"] == 1
    assert weighted["high_minus_low"] == weighted["greedy_gap"] == 348 / 349
    assert weighted["intervals"]["greedy_gap"] == weighted["ci95"]
    assert weighted["low_to_middle"] == pytest.approx(log(2))
    assert weighted["midpoint"] == pytest.approx(
        (weighted["log_odds_low"] + weighted["log_odds_high"]) / 2
    )
    first, second, third = result["contrasts"]
    assert [(p["right"], p["left"]) for p in (first, second, third)] == [
        ("decision_weighted", "continued_full"),
        ("decision_weighted", "full"),
        ("continued_full", "full"),
    ]
    assert first["flips"]["high"]["check_to_direct"] == 1
    assert first["delta"]["log_odds_gap"] == pytest.approx(log(1.5) * 175 / 349)
    assert first["ci95"] == second["ci95"]
    assert all(bounds == [0, 0] for bounds in third["ci95"].values())
    rng = Random(42)
    delta = [0 if i % 2 else log(1.5) for i in range(349)]
    samples = [fmean(rng.choices(delta, k=349)) for _ in range(1000)]
    cuts = quantiles(samples, n=40, method="inclusive")
    assert first["ci95"]["log_odds_gap"] == pytest.approx([cuts[0], cuts[-1]])


@pytest.mark.parametrize(
    "damage", ["missing", "triplet", "duplicate", "reorder", "revisit", "label", "nan", "outcome"]
)
def test_reject_misaligned_or_unscored_panels(damage):
    rows, seen = _arms()
    weighted = rows["decision_weighted"]
    full = rows["full"]
    if damage == "missing":
        full.pop()
    if damage == "triplet":
        full[-2], full[-1] = full[-1], full[-2]
    if damage == "duplicate":
        full[-3:] = full[-6:-3]
    if damage == "reorder":
        weighted[-6:] = weighted[-3:] + weighted[-6:-3]
    if damage == "revisit":
        seen.pop()
    if damage == "label":
        weighted[4]["teacher"] = "count_orders"
    if damage == "nan":
        weighted[-1]["scores"]["compute"] = float("nan")
    if damage == "outcome":
        weighted[-1]["outcome"] = None
    with pytest.raises(ValueError):
        analyze(rows, seen)
