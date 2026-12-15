"""Paired skill rates with known opportunities, dependence and discordances."""

import json

import pytest

from skepticrl.evaluation.behavior import BEHAVIOR_LABELS
from skepticrl.evaluation.skill_comparison import PRIMARY_SKILLS, SECONDARY_SKILLS, compare_skills
from skepticrl.evaluation.skills import skill_metrics
from skepticrl.grader import Outcome


def _cohort(policy="base", conflicts=3):
    tasks = [
        ("paired", "clean"),
        ("paired", "stale"),
        ("paired", "unrecoverable_stale"),
        *[("observable", "conflict")] * conflicts,
        ("deployment", "clean"),
    ]
    return [
        {
            "task_id": str(i),
            "policy": policy,
            "split": "dev",
            "track": track,
            "group_id": "g" if track == "paired" else None,
            "fault": fault,
            "outcome": Outcome.WRONG,
            "abstained": False,
            "first_move": "compute",
            "behavior": {
                **dict.fromkeys(BEHAVIOR_LABELS, False),
                "pagination_completion_rate": None,
            },
            "skills": {
                "any_check": False,
                "proof": None,
                "extra_evidence_attempt_rate": False,
                "unfinished_replica_rate": None,
                "unfinished_primary_rate": None,
            },
        }
        for i, (track, fault) in enumerate(tasks)
    ]


def _replica(row, unfinished):
    row["behavior"].update(replica_read_rate=True, pagination_completion_rate=not unfinished)
    row["skills"]["unfinished_replica_rate"] = unfinished


def test_fixed_cohorts_match_skill_counts_and_exact_discordances():
    left, right = _cohort(conflicts=6), _cohort("full", conflicts=6)
    left[3]["outcome"] = Outcome.ANSWER
    for row in right[4:9]:
        row["outcome"] = Outcome.ANSWER
    right[2].update(outcome=Outcome.ABSTAIN, abstained=True)
    right[2]["skills"]["proof"] = "stale_sources"
    right[0].update(outcome=Outcome.PREMATURE, abstained=True)
    result = compare_skills({"base": left, "full": right}, resamples=0)[0]["metrics"]
    assert tuple(result) == (*PRIMARY_SKILLS, *SECONDARY_SKILLS)
    for side, rows in (("left", left), ("right", right)):
        counts = skill_metrics(rows)["counts"]
        for key in result.keys() & counts.keys():
            assert result[key][side] == counts[key]
    assert result["conflict_recovery_rate"] == {
        "left": {"numerator": 1, "denominator": 6},
        "right": {"numerator": 5, "denominator": 6},
        "delta": pytest.approx(4 / 6),
        "left_only": 1,
        "right_only": 5,
        "mcnemar_p": 14 / 64,
        "valid_draws": 0,
        "ci95": None,
    }
    assert result["missing_records_recall"]["delta"] == 1
    assert result["missing_records_recall"]["mcnemar_p"] == 1
    assert result["clean_success_rate"]["mcnemar_p"] == 1
    assert result["false_refusal_rate"]["delta"] == 1 / 9
    assert result["false_refusal_rate"]["right_only"] == 1
    for key in ("false_refusal_rate", "replica_read_rate", "freshness_check_rate"):
        assert result[key]["mcnemar_p"] is None  # Multiple eligible siblings.


def test_conditional_rates_recompute_denominators_and_shared_opportunities():
    left, right = _cohort(), _cohort("full")
    _replica(left[3], True)
    _replica(left[4], False)
    _replica(right[3], False)
    _replica(right[5], True)
    arms = {"base": left, "full": right}
    result = compare_skills(arms, seed=42, resamples=2)[0]["metrics"]
    raw, shared = result["unfinished_replica_rate"], result["shared_unfinished_replica_rate"]
    # Observable samples [3,3,3] and [5,3,4] have deltas -1 and 0 respectively.
    assert raw["delta"] == 0
    assert raw["ci95"] == pytest.approx([-0.975, -0.025])
    for key in (
        "unfinished_replica_rate",
        "pagination_completion_rate",
        "eligible_cursor_error_rate",
    ):
        assert (
            result[key]["left_only"]
            is result[key]["right_only"]
            is result[key]["mcnemar_p"]
            is None
        )
    assert shared["right"] == {"numerator": 0, "denominator": 1}
    assert shared["left_only"] == 1 and shared["right_only"] == 0
    assert shared["delta"] == -1 and shared["ci95"] == [-1, -1]
    assert shared["mcnemar_p"] is None
    # One draw contains only task 4 in the observable track. The right arm
    # has no replica opportunity there, so this draw only drops for some rates.
    sparse = compare_skills(arms, seed=3, resamples=2)[0]["metrics"]
    assert sparse["unfinished_replica_rate"]["valid_draws"] == 1
    assert sparse["unfinished_replica_rate"]["ci95"] is None
    assert sparse["shared_unfinished_replica_rate"]["valid_draws"] == 1
    assert sparse["replica_read_rate"]["valid_draws"] == 2


def test_shared_draws_preserve_tracks_triplets_and_arm_order():
    a, b = _cohort(), _cohort("full")
    a[0]["behavior"]["freshness_check_rate"] = True
    b[1]["behavior"]["freshness_check_rate"] = True
    b[-1]["behavior"]["freshness_check_rate"] = True
    b[3]["outcome"] = Outcome.ANSWER
    result = compare_skills({"a": a, "b": b[::-1], "c": b}, resamples=99)
    assert result == compare_skills({"a": a[::-1], "b": b, "c": b[::-1]}, resamples=99)
    assert [(p["left"], p["right"]) for p in result] == [("a", "b"), ("a", "c"), ("b", "c")]
    first, second, same = [p["metrics"] for p in result]
    assert first == second
    assert first["freshness_check_rate"]["ci95"] == pytest.approx([1 / 7] * 2)
    assert first["conflict_recovery_rate"]["ci95"] == [0, 1]
    assert same["conflict_recovery_rate"]["ci95"] == [0, 0]


def test_absent_opportunities_and_invalid_cohorts():
    a, b = _cohort(), _cohort()
    for row in a + b:
        if row["fault"] == "conflict":
            row["fault"] = "duplicates"
    _replica(a[3], True)
    assert compare_skills({"base": a}) == []
    result = compare_skills({"base": a, "full": b}, resamples=25)[0]["metrics"]
    for key in (
        "conflict_recovery_rate",
        "unfinished_replica_rate",
        "shared_unfinished_replica_rate",
    ):
        assert result[key]["delta"] is result[key]["ci95"] is result[key]["mcnemar_p"] is None
        assert result[key]["valid_draws"] == 0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="triplet"):
        compare_skills({"a": a[1:], "b": b[1:]})
    with pytest.raises(ValueError, match="Mismatched"):
        compare_skills({"a": a, "b": b[1:]})
    for draws in (-1, 1, False, 2.5):
        with pytest.raises(ValueError, match="resamples"):
            compare_skills({"a": a, "b": b}, resamples=draws)
