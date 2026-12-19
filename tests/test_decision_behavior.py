"""Synthetic outcomes on the frozen Dev cohort. No model, tokenizer or private data."""

from copy import deepcopy

import pytest

from skepticrl.agents import compact_plan
from skepticrl.benchmark.generator import cases
from skepticrl.benchmark.store import encode
from skepticrl.evaluation import decision_behavior
from skepticrl.evaluation.behavior import BEHAVIOR_LABELS
from skepticrl.evaluation.metrics import _UNAVAILABLE
from skepticrl.grader import Outcome


@pytest.fixture
def episodes():
    rows = []
    for case in compact_plan.dev_cases([vars(c) for c in cases("dev")]):
        sampled = case["track"] == "deployment"
        fault = compact_plan._deployment_fault(case) if sampled else case["options"]["fault"]
        refused = fault in _UNAVAILABLE
        rows.append(
            {
                **{k: case[k] for k in ("task_id", "group_id", "track")},
                "policy": "standard",
                "split": "dev",
                "risk": case["options"]["failure_rate"],
                "fault": fault,
                "outcome": Outcome.ABSTAIN if refused else Outcome.ANSWER,
                "abstained": refused,
                "success": True,
                "first_move": "count_orders",
                "reward": 0.875 if sampled else 0.25,
                "cost": 1,
                "behavior": dict.fromkeys(BEHAVIOR_LABELS, False),
                "skills": {
                    "any_check": True,
                    "proof": "missing_records" if refused else None,
                    "extra_evidence_attempt_rate": True,
                    "unfinished_replica_rate": None,
                    "unfinished_primary_rate": None,
                },
                "format_errors": 0,
                "format_recovered": False,
                "first_attempt_valid": True,
                "truncations": 0,
                "completion_tokens": 100,
            }
        )
    return {a: deepcopy(rows) for a in ("decision_weighted", "continued_full", "full")}


def test_compact_estimates_preserve_signs_denominators_and_shared_draws(episodes):
    for r in episodes["continued_full"]:
        if r["track"] == "deployment":
            r["reward"] = 0.75
    weighted = episodes["decision_weighted"]
    # One failed triplet, one failed deployment task and one recovered format error.
    next(r for r in weighted if r["track"] == "paired" and r["fault"] == "clean").update(
        outcome=Outcome.WRONG, success=False
    )
    next(r for r in weighted if r["track"] == "deployment" and r["fault"] == "clean").update(
        outcome=Outcome.PREMATURE, abstained=True, success=False, reward=-1
    )
    weighted[0].update(format_errors=2, first_attempt_valid=False, format_recovered=True)
    result = decision_behavior.summarize(episodes)
    assert (result["resamples"], result["bootstrap_seed"]) == (1000, 42)
    left, right, effect = result["pairs"]
    assert [(p["right"], p["left"]) for p in result["pairs"]] == [
        ("continued_full", "full"),
        ("decision_weighted", "full"),
        ("decision_weighted", "continued_full"),
    ]
    assert left["ci95"]["expected_utility"] == [-0.125, -0.125]
    assert right["delta"]["expected_utility"] == -1.875 / 120
    assert effect["delta"]["expected_utility"] == 0.125 - 1.875 / 120
    assert effect["delta"]["pdsr"] == pytest.approx(-1 / 20)
    assert effect["ci95"]["pdsr"] == right["ci95"]["pdsr"]
    assert effect["losses"] == 2
    arm = result["arms"]["decision_weighted"]
    assert arm["counts"]["abstention_recall"] == {"numerator": 28, "denominator": 28}
    assert arm["counts"]["recovery_rate"] == {"numerator": 14, "denominator": 14}
    assert arm["skills"]["counts"]["false_refusal_rate"] == {"numerator": 1, "denominator": 172}
    assert arm["format"]["counts"]["episode_format_error_rate"] == {
        "numerator": 1,
        "denominator": 200,
    }
    assert arm["risk_bands"]["low"]["n"] == 48
    assert len(result["skill_pairs"]) == 3
    report = decision_behavior.render(result)
    assert "Decision-weighted − Continued Full" in report and "95%" in report
    assert "19/20" in report and "1/172" in report
    public = encode(result) + report.encode()
    assert not any(row["task_id"].encode() in public for row in weighted)


def test_requires_ordered_complete_dev_on_all_arms(episodes):
    rows = episodes["full"]
    rows.reverse()
    with pytest.raises(ValueError, match="order"):
        decision_behavior.summarize(episodes)
    rows.reverse()
    for changed in ({"split": "train"}, {"policy": "other"}, {"reward": float("nan")}):
        with pytest.raises(ValueError, match="Standard Dev"):
            decision_behavior.summarize({**episodes, "full": [{**rows[0], **changed}, *rows[1:]]})
    with pytest.raises(ValueError, match="both continuations"):
        decision_behavior.summarize({"full": rows})
