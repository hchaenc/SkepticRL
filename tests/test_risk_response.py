import pytest

from skepticrl.evaluation.risk_response import HIGH, LOW, paired_response
from skepticrl.scenario import RISK_GRID

TASKS = ["a", "b", "c", "d"]
ROWS = [
    (task, risk, task == "a" or task == "b" and risk == HIGH or task == "c" and risk == LOW)
    for task in TASKS
    for risk in RISK_GRID
]


def test_paired_switches_and_whole_task_resampling():
    result = paired_response(TASKS, ROWS)
    assert result == paired_response(TASKS, reversed(ROWS))
    assert result["high_only"] == result["low_only"] == 1
    assert result["high_minus_low"] == 0
    assert result["by_risk"][0] == {"failure_rate": LOW, "checked": 2}
    assert result["ci95"][0] < 0 < result["ci95"][1]
    # With fixed decisions within each task, independent resampling would give a spurious spread.
    stable = [(task, risk, task == "a") for task, risk, _ in ROWS]
    assert paired_response(TASKS, stable)["ci95"] == [0, 0]
    assert paired_response(["b"], [r for r in ROWS if r[0] == "b"])["ci95"] == [1, 1]


@pytest.mark.parametrize(
    "extra",
    [[], [ROWS[0]], [("e", HIGH, True)], [("d", HIGH, None)], [("d", 0.7, True)]],
)
def test_reject_unpaired_or_unscored(extra):
    with pytest.raises(ValueError):
        paired_response(TASKS, ROWS[:-1] + extra)


def test_reject_duplicate_task_roster():
    with pytest.raises(ValueError):
        paired_response(TASKS + ["c"], ROWS)
