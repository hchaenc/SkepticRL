"""A Train smoke, a role swap or invalid low-risk actions cannot earn a Dev target."""

import json
from pathlib import Path

import pytest

from skepticrl.evaluation.grpo_targets import dev_targets


@pytest.fixture
def inputs():
    plan = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/data/sft-compact-plan.json").read_bytes()
    )

    def cell(n, d):
        return {"numerator": n, "denominator": d}

    arm = {
        "n": 200,
        "n_deployment": 120,
        "expected_utility": 0.8020411848643219,
        "counts": {"pdsr": cell(17, 20), "abstention_recall": cell(25, 28)},
        "skills": {"counts": {"false_refusal_rate": cell(0, 172)}},
    }
    risk = {
        "tasks": 349,
        "by_risk": [
            {"failure_rate": rate, "checked": n, "counts": {"compute": 349 - n, "count_orders": n}}
            for rate, n in ((0.01, 104), (0.10, 210), (0.80, 332))
        ],
    }
    return plan["cohorts"], arm, risk


def test_goals_do_not_use_rounded_percentages(inputs):
    assert dev_targets(*inputs)["target_met"]
    low, _, high = inputs[2]["by_risk"]
    low.update(checked=105, counts={"compute": 244, "count_orders": 105})
    result = dev_targets(*inputs)
    assert result["eligible"] and not result["target_met"]
    assert not result["goals"]["low"]
    high.update(checked=331, counts={"compute": 18, "query_replica": 331})
    assert not dev_targets(*inputs)["eligible"]


def test_direct_substitution_and_guardrails(inputs):
    _, arm, risk = inputs
    low = risk["by_risk"][0]
    low["counts"].update(compute=244, invalid=1)
    assert not dev_targets(*inputs)["eligible"]
    low["counts"].update(compute=245, invalid=0)
    arm["expected_utility"] = 0.802
    arm["counts"]["pdsr"]["numerator"] = 16
    arm["counts"]["abstention_recall"]["numerator"] = 24
    arm["skills"]["counts"]["false_refusal_rate"]["numerator"] = 1
    result = dev_targets(*inputs)
    assert not result["eligible"] and not result["target_met"]
    assert all(result["goals"].values())
    assert [k for k, v in result["guards"].items() if v] == ["valid_endpoints"]


def test_wrong_split_or_denominators(inputs):
    cohorts, arm, risk = inputs
    with pytest.raises(ValueError, match="Dev-200"):
        dev_targets(cohorts, arm, {**risk, "tasks": 64})
    with pytest.raises(ValueError, match="Dev-200"):
        dev_targets({**cohorts, "dev": {"selection_sha256": "test"}}, arm, risk)
    arm["counts"]["pdsr"]["denominator"] = 19
    with pytest.raises(ValueError, match="Dev count"):
        dev_targets(*inputs)
    risk["by_risk"][0]["checked"] = 0
    with pytest.raises(ValueError, match="risk counts"):
        dev_targets(*inputs)
