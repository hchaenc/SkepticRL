import json

import pytest

from skepticrl.training.grpo_break_even import summarize_break_even, training_margins
from skepticrl.training.grpo_pilot import CONTROLS


def _pilot():
    # One switch on the first fixed control. Other pairs are inert fixtures.
    before = [
        {
            "rl_index": i,
            "risk": 0.02,
            "fault": "clean",
            "checked": False,
            "success": True,
            "abstained": False,
            "outcome": "correct_answer",
            "cost": 3,
            "reward": 1 - 0.5 * 3 / 38,
            "format_errors": 0,
        }
        for i in CONTROLS
    ]
    after = [row.copy() for row in before]
    after[0].update(checked=True, cost=10, reward=1 - 0.5 * 10 / 38)
    return {"mode": "pilot", "controls": {"before": before, "after": after}}


def test_count_first_prices_real_replica_reads_and_evidence_backed_refusal():
    result = summarize_break_even(_pilot())
    loss = 0.5 * 7 / 38
    # Three replica pages after a mismatch. Direct receives -1 on either fault.
    gain = 0.7 * 1 + 0.3 * 0.7 - 0.5 * (10 + 3 * 5) / 38 - (-1)
    crossing = loss / (loss + gain)
    assert result["n"] == 1
    assert result["mean_clean_loss"] == pytest.approx(loss)
    assert result["mean_fault_gain"] == pytest.approx(gain)
    assert result["common_risk_crossing"] == pytest.approx(crossing)
    assert result["per_task_crossing"]["median"] == pytest.approx(crossing)
    assert result["count_better_at_advertised_risk"] == 0
    assert result["mean_delta_at_advertised_risk"] == pytest.approx(0.02 * gain - 0.98 * loss)
    assert "rl_index" not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("change", [{"cost": 9}, {"reward": 1.0}, {"outcome": "wrong_answer"}])
def test_rejects_unmatched_clean_route(change):
    pilot = _pilot()
    pilot["controls"]["after"][0].update(change)
    with pytest.raises(ValueError, match="scripted clean"):
        summarize_break_even(pilot)


def test_no_switches_do_not_imply_a_zero_threshold():
    pilot = _pilot()
    pilot["controls"]["after"] = pilot["controls"]["before"]
    with pytest.raises(ValueError, match="added checks"):
        summarize_break_even(pilot)


def test_training_margins_use_advertised_risk_and_include_ties():
    rows = [{"risk": 0.10, "source": "mixed_success_failure"}, {"risk": 0.03, "source": "constant"}]
    report = {"groups": rows, "plan": {"indices": [21, 22]}}
    result = training_margins(report)
    assert result["mixed_success_failure"]["n"] == 1
    assert result["mixed_success_failure"]["mean_delta"] == pytest.approx(0.14987096774193553)
    assert result["by_advertised_risk"]["0.03"]["n"] == 1
    rows[0].update(source="constant")
    assert training_margins(report)["mixed_success_failure"]["mean_delta"] is None
    rows[1].update(risk=0.80)
    with pytest.raises(ValueError, match="Advertised risk"):
        training_margins(report)
