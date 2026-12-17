"""Exercise decision boundaries with no model, network, tokenizer or Dev data."""

from copy import deepcopy

import pytest

from skepticrl.training import grpo_monitor as monitor
from skepticrl.training import grpo_pilot as pilot
from skepticrl.training.grpo_panel import panel_keys


def _phase(sha):
    rows = []
    for key in panel_keys():
        kind = key["kind"]
        rows.append(
            {
                **key,
                "outcome": {
                    "low": "compute",
                    "high": "count_orders",
                    "recoverable": "correct_answer",
                    "unavailable": "correct_abstention",
                }[kind],
                "success": True,
                "abstained": kind == "unavailable",
                "checked": kind != "low",
                "format_errors": 0,
                "truncations": 0,
            }
        )
    return {"rows": rows, "policy_sha256": sha}


def _review(panels, n=7):
    return monitor.review(
        panels,
        initial="full",
        steps=[{"policy_sha256": str(i)} for i in range(1, n + 1)],
        final=str(n),
        planned_steps=7,
    )


@pytest.fixture
def panels():
    return {"before": _phase("full"), "mid": _phase("4"), "after": _phase("7")}


@pytest.mark.parametrize(
    ("metric", "change"),
    [
        ("high_checks", -4),
        ("valid_refusals", -2),
        ("recoveries", -2),
        ("format_cases", 2),
        ("invalid_decisions", 2),
        ("false_refusals", 2),
    ],
)
def test_hold_uses_net_decline_and_inclusive_boundary(panels, metric, change):
    before = monitor.counts(panels["before"]["rows"])
    close = dict(before)
    close[metric] += change + (1 if change < 0 else -1)
    assert not monitor.reasons(before, close)
    hit = dict(before)
    hit[metric] += change
    expected = [metric, "check_gap"] if metric == "high_checks" else [metric]
    assert monitor.reasons(before, hit) == expected
    assert not monitor.reasons(hit, before)


def test_reloaded_regression_keeps_archive_and_reports_hold(panels):
    last = panels["after"]["rows"]
    last[-1].update(outcome="premature_abstention", success=False)
    last[-2].update(outcome="wrong_answer", success=False, abstained=False)
    # Multiple retries on one recovered case count once.
    last[128]["format_errors"] = 2
    last[129]["format_errors"] = 1
    review = _review(panels)
    assert review["decision"] == "HOLD" and not review["stopped_early"]
    assert review["reasons"] == {"mid": [], "after": ["valid_refusals", "format_cases"]}
    assert review["counts"]["after"]["format_cases"] == 2
    assert "14/16" in monitor.markdown(review)
    assert "after reload" in pilot.decision_line({"monitor": review})


def test_invalid_is_not_a_direct_choice_or_missing_data(panels):
    rows = panels["after"]["rows"]
    rows[0].update(outcome="invalid", success=False, format_errors=1, truncations=1)
    rows[2].update(outcome="other", success=False, abstained=True)
    review = _review(panels)
    after = review["counts"]["after"]
    assert after["low_checks"] == 0 and after["low_direct"] == 62
    assert after["invalid_decisions"] == 2 and after["truncated_cases"] == 1
    assert review["reasons"]["after"] == ["invalid_decisions"]
    assert "62/64" in monitor.markdown(review)


def test_review_is_not_an_automatic_pass_or_a_dev_threshold(panels):
    for p in panels.values():
        for row in p["rows"][:128:2]:
            row.update(checked=True, outcome="count_orders")
    review = _review(panels)
    assert review["counts"]["after"]["high_minus_low"] == 0
    assert review["decision"] == "REVIEW"
    assert "REVIEW" in pilot.decision_line({"monitor": review})


def test_false_refusal_and_recovery_have_answerable_denominators(panels):
    rows = panels["after"]["rows"]
    for r in rows[128:130]:
        r.update(outcome="wrong_abstention", abstained=True, success=False)
    after = _review(panels)
    assert after["reasons"]["after"] == ["recoveries", "false_refusals"]
    assert after["counts"]["after"]["valid_refusals"] == 16


def test_stale_policy_missing_rows_and_wrong_outcomes_rejected(panels):
    bad = deepcopy(panels)
    bad["mid"]["policy_sha256"] = "full"
    with pytest.raises(ValueError, match="policy"):
        _review(bad)
    rows = panels["after"]["rows"]
    for index, update in [
        (0, {"fault": "stale"}),
        (1, {"case_id": rows[3]["case_id"]}),
        (0, {"checked": True}),
        (0, {"outcome": "other"}),
        (0, {"checked": 0}),
        (-1, {"outcome": "correct_answer"}),
        (-1, {"success": False}),
        (-1, {"checked": False}),
        (-1, {"truncations": 1}),
        (128, {"format_errors": 4}),
        (-1, {"format_errors": -1}),
        (-1, {"abstained": False}),
    ]:
        modified = deepcopy(rows)
        modified[index].update(update)
        with pytest.raises(ValueError, match="monitor"):
            monitor.counts(modified)
    panels["after"]["policy_sha256"] = "4"
    with pytest.raises(ValueError, match="midpoint"):
        _review(panels, 4)
    with pytest.raises(ValueError, match="monitor"):
        _review({"before": panels["before"]})


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (33, 62, []),
        (34, 63, ["low_checks"]),
        (32, 60, ["check_gap"]),
        (34, 62, ["low_checks", "check_gap"]),
        (64, 64, ["low_checks", "check_gap"]),
        (20, 64, []),
    ],
)
def test_new_guards_and_legacy_replay(panels, low, high, expected):
    before = dict(monitor.counts(panels["before"]["rows"]), low_checks=30, high_checks=62)
    current = dict(before, low_checks=low, high_checks=high)
    assert monitor.reasons(before, current, legacy=True) == []
    assert monitor.reasons(before, current) == expected


def test_low_check_hold_stops_at_four_and_survives_reload(panels):
    for row in panels["mid"]["rows"][:8]:
        if row["kind"] == "low":
            row.update(outcome="count_orders", checked=True)
    panels["after"]["policy_sha256"] = "4"
    result = _review(panels, 4)
    assert result["stopped_early"] and result["decision"] == "HOLD"
    assert result["reasons"] == {"mid": ["low_checks", "check_gap"], "after": []}
