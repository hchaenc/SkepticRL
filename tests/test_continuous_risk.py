"""No model, tokenizer or exported dialogues are needed for the paired estimator."""

import json
import math

import pytest

from skepticrl.evaluation.continuous_risk import TOOLS, continuous_response, score_tools
from skepticrl.evaluation.risk_response import HIGH, LOW, paired_response
from skepticrl.scenario import RISK_GRID

ENDPOINTS = (LOW, HIGH)


def _scores(compute=-3.0):
    return {
        "compute": [compute],
        "count_orders": [-1.0, -1.0],
        "query_replica": [-1.5, -0.25, -1.25],
        "get_metadata": [-1.0, -2.0],
    }


def test_full_name_probabilities_are_unconditional_on_candidate_selection():
    result = score_tools(_scores())
    totals = dict(zip(TOOLS, (-3, -2, -3, -3), strict=True))
    assert result["log_probs"] == totals
    assert result["probabilities"] == pytest.approx({k: math.exp(v) for k, v in totals.items()})
    assert result["log_odds"] == pytest.approx(math.log(math.e + 2))
    assert result["mass"] == pytest.approx(math.exp(-2) + 3 * math.exp(-3))


def test_logsumexp_survives_underflow_and_does_not_hide_outlying_mass():
    tiny = {name: [-1000.0] for name in TOOLS}
    assert score_tools(tiny)["log_odds"] == pytest.approx(math.log(3))
    assert score_tools(tiny)["mass"] == 0
    rows = [("x", LOW, tiny), ("x", HIGH, _scores(0))]
    high = continuous_response(["x"], rows, ENDPOINTS)["by_risk"][-1]
    assert high["mean_mass"] > 1 and high["mass_above_one"] == 1


@pytest.mark.parametrize(
    "bad", [None, [], -1, [True], [0.01], [float("nan")], [float("inf")], [-math.inf], [-100_000]]
)
def test_invalid_token_scores(bad):
    with pytest.raises(ValueError, match="compute"):
        score_tools({**_scores(), "compute": bad})


def test_reject_missing_or_extra_names():
    scores = _scores()
    del scores["query_replica"]
    for bad in (scores, {**_scores(), "query_orders": [-3]}):
        with pytest.raises(ValueError, match="four"):
            score_tools(bad)


def test_paired_contrast_uses_same_task_draws_in_full_grid_and_at_endpoints():
    tasks = [f"private-{i}" for i in range(8)]
    decisions = [
        (key, risk, i < 3 or (risk == HIGH and i in (3, 5)) or (risk == LOW and i == 7))
        for i, key in enumerate(tasks)
        for risk in RISK_GRID
    ]
    # Decreasing log p(compute) by one increases log odds by one.
    rows = [(key, risk, _scores(-3 - int(checked))) for key, risk, checked in decisions]
    result = continuous_response(tasks, reversed(rows), RISK_GRID)
    subset = continuous_response(tasks, (r for r in rows if r[1] in ENDPOINTS), ENDPOINTS)
    greedy = paired_response(tasks, decisions)
    assert result["tasks"] == 8
    assert [row["failure_rate"] for row in result["by_risk"]] == list(RISK_GRID)
    assert subset["by_risk"] == [result["by_risk"][i] for i in (0, -1)]
    assert result["positive"] == 2 and result["negative"] == 1 and result["ties"] == 5
    assert result["median_delta"] == 0
    assert result["high_minus_low"] == subset["high_minus_low"] == pytest.approx(1 / 8)
    assert result["ci95"] == subset["ci95"] == pytest.approx(greedy["ci95"])
    assert "private-" not in json.dumps(result, allow_nan=False)


def test_identical_per_task_decisions_have_no_bootstrap_spread():
    tasks = ["first", "second"]
    rows = [(task, r, _scores(-3 - i)) for i, task in enumerate(tasks) for r in ENDPOINTS]
    report = continuous_response(tasks, rows, ENDPOINTS)
    assert report["ci95"] == [0, 0]
    mean = report["by_risk"][0]
    assert mean["mean_probabilities"]["compute"] == pytest.approx((math.exp(-3) + math.exp(-4)) / 2)
    assert mean["mean_mass"] == pytest.approx(sum(mean["mean_probabilities"].values()))
    assert mean["min_mass"] < mean["mean_mass"]


def test_bad_grids_never_drop_a_task_or_switch_profiles():
    rows = [("x", r, _scores()) for r in ENDPOINTS]
    for tasks, obs, grid in (
        ([], [], ENDPOINTS),
        (["x", "x"], rows, ENDPOINTS),
        (["x"], rows, tuple(reversed(ENDPOINTS))),
        (["x"], rows, RISK_GRID),
        (["x", "y"], rows, ENDPOINTS),
        (["x"], rows + rows[:1], ENDPOINTS),
        (["x"], rows + [("y", LOW, _scores())], ENDPOINTS),
        (["x"], rows + [("x", 0.02, _scores())], ENDPOINTS),
    ):
        with pytest.raises(ValueError):
            continuous_response(tasks, obs, grid)
