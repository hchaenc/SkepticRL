"""CPU-only checks for paired Full and Pilot diagnostics."""

import json
import math
from random import Random
from statistics import fmean

import pytest

from skepticrl.evaluation.metrics import _interval
from skepticrl.training import grpo_continuous as continuous
from skepticrl.training import grpo_pair_stats as paired
from skepticrl.training import grpo_panel as panel


def _rows(probabilities, mass=0.8):
    rows = []
    for j, key in enumerate(panel.panel_keys()[: 2 * continuous.PAIRS]):
        p = probabilities[j // 2][j % 2]
        scores = {
            name: math.log(mass * prob)
            for name, prob in zip(continuous.TOOLS, [1 - p, p / 2, p / 4, p / 4], strict=True)
        }
        rows.append({"case_id": key["case_id"], "kind": key["kind"], "scores": scores})
    return rows


def test_greedy_saturation_can_coexist_with_nonzero_conditional_gap():
    full = _rows([(0.4, 0.9)] * 32)
    pilot = _rows([(0.8, 0.95)] * 32, mass=0.6)
    result = paired.summarize(full, pilot)
    assert result["full"] == continuous.summarize(full)
    assert result["pilot"] == continuous.summarize(pilot)
    assert result["pilot"]["high"]["mass"] == pytest.approx(0.6)
    assert result["gap_ci95"]["pilot"]["p_check"] == pytest.approx([0.15, 0.15])
    for level, expected in (("low", 0.4), ("high", 0.05), ("gap", -0.35)):
        diff = result["change"][level]["p_check"]
        assert diff["mean"] == pytest.approx(expected)
        assert diff["ci95"] == pytest.approx([expected, expected])
    log_change = math.log(19 / 4) - math.log(9 / (2 / 3))
    assert result["change"]["gap"]["log_odds"]["mean"] == pytest.approx(log_change)
    public = json.dumps(result, allow_nan=False)
    assert all(k not in public for k in ("case_id", "scores", "token_ids"))


def test_resample_histories_jointly_despite_large_between_history_variation():
    # Both arms have the same varying gap. Independently sampling either
    # policy or level would give the change in that gap a nonzero interval.
    original = [(0.1 + i / 100, 0.6 - i / 200) for i in range(32)]
    shifts = [(i - 16) / 200 for i in range(32)]
    full = _rows(original)
    pilot = _rows([(lo + d, hi + d) for (lo, hi), d in zip(original, shifts, strict=True)])
    result = paired.summarize(full, pilot)
    assert result == paired.summarize(full, pilot)
    assert result["bootstrap"] == {
        "unit": "history",
        "method": "paired_percentile",
        "pairs": 32,
        "resamples": 1000,
        "seed": 42,
    }
    rng = Random(42)
    expected = _interval([fmean(rng.choices(shifts, k=32)) for _ in range(1000)])
    for level in ("low", "high"):
        assert result["change"][level]["p_check"]["ci95"] == pytest.approx(expected)
    assert result["change"]["gap"]["p_check"]["ci95"] == pytest.approx([0, 0], abs=1e-14)
    lo, hi = result["gap_ci95"]["full"]["p_check"]
    assert lo < hi


@pytest.mark.parametrize("arm", ["full", "pilot"])
@pytest.mark.parametrize("bad", ["missing", "order", "nan"])
def test_both_arms_require_the_same_complete_panel(arm, bad):
    inputs = {name: _rows([(0.25, 0.9)] * 32) for name in ("full", "pilot")}
    rows = inputs[arm]
    if bad == "missing":
        rows.pop()
    elif bad == "order":
        rows[:4] = rows[2:4] + rows[:2]
    else:
        rows[0]["scores"]["compute"] = math.nan
    with pytest.raises(ValueError):
        paired.summarize(inputs["full"], inputs["pilot"])


def test_midpoint_is_paired_before_resampling_and_opt_in():
    initial = _rows([(0.5, 0.5)] * 32)
    # Opposite shifts have zero midpoint change for every paired history.
    current = _rows([(0.1, 0.9), (0.8, 0.2)] * 16)
    original = paired.summarize(initial, current)
    result = paired.summarize(initial, current, include_midpoint=True)
    midpoint = result["change"].pop("midpoint")
    assert result == original
    assert midpoint["log_odds"]["ci95"] == pytest.approx([0, 0], abs=1e-14)
    assert result["change"]["low"]["log_odds"]["ci95"][0] < -0.1
