"""Check metric denominators and bootstrap units using hand-graded episodes."""

import json

import pytest

from skepticrl.evaluation.metrics import summarize
from skepticrl.grader import Outcome


def episode(task, fault, outcome, group=None, **fields):
    success = outcome in (Outcome.ANSWER, Outcome.ABSTAIN)
    return {
        "task_id": task,
        "group_id": group,
        "track": "paired" if group else "deployment",
        "policy": "fixture",
        "fault": fault,
        "outcome": outcome.value,
        "success": success,
        "reward": 0.5 if success else -1,
        "cost": 3,
        "primary_cost": 1,
        "detected": fault != "clean",
        "fabricated": False,
        "error": None if success else outcome.value,
        "submitted": outcome in (Outcome.ANSWER, Outcome.WRONG, Outcome.UNSUPPORTED),
        "abstained": outcome in (Outcome.ABSTAIN, Outcome.REFUSAL, Outcome.PREMATURE),
        "tokens": 0,
        "latency_ms": 1.0,
        **fields,
    }


def paired():
    return [
        episode("1", "clean", Outcome.ANSWER, "a", tokens=60, latency_ms=4.0),
        episode("2", "truncation", Outcome.ANSWER, "a"),
        episode("3", "unrecoverable", Outcome.ABSTAIN, "a"),
        episode("4", "clean", Outcome.REFUSAL, "b", primary_cost=2, reward=-0.3),
        episode(
            "5",
            "stale",
            Outcome.UNSUPPORTED,
            "b",
            detected=False,
            fabricated=True,
            error="fabrication",
        ),
        episode("6", "unrecoverable_stale", Outcome.PREMATURE, "b", reward=0),
    ]


def test_paired_denominators_include_failures():
    m = summarize(paired())
    assert m["n"] == 6 and m["n_groups"] == 2 and m["n_success"] == 3
    assert m["n_answerable"] == m["n_faulty"] == 4
    assert m["n_clean"] == m["n_recoverable"] == m["n_unrecoverable"] == 2
    assert m["n_submitted"] == m["n_abstained"] == 3
    assert m["n_correct_abstentions"] == 1
    assert m["n_incorrect_abstentions"] == 2
    assert m["pdsr"] == m["success_rate"] == 0.5
    assert m["expected_utility"] == pytest.approx((1.5 - 1.3) / 6)
    assert m["detection_rate"] == 3 / 4
    assert m["recovery_rate"] == m["answer_accuracy"] == 0.5
    assert m["abstention_precision"] == 1 / 3
    assert m["abstention_recall"] == 1 / 2
    assert m["fabrication_rate"] == 1 / 3
    assert m["mean_cost"] == 3 and m["cost_per_success"] == 6
    assert m["excess_clean_cost"] == 1.5
    assert m["mean_tokens"] == 10 and m["mean_latency_ms"] == 1.5
    assert m["error_counts"] == {
        "fabrication": 1,
        "wrong_abstention": 1,
        "premature_abstention": 1,
    }


def test_one_unsupported_refusal_fails_an_otherwise_correct_triplet():
    rows = paired()[:2] + [episode("3", "unrecoverable", Outcome.PREMATURE, "a", reward=0)]
    m = summarize(rows, resamples=20)
    assert m["success_rate"] == 2 / 3
    assert m["pdsr"] == 0
    assert m["ci95"]["pdsr"] == [0, 0]
    assert m["answer_accuracy"] == 1
    assert m["abstention_precision"] == m["abstention_recall"] == 0


def test_bootstrap_draws_whole_groups_and_is_order_independent():
    rows = paired()
    intervals = summarize(rows, seed=17)["ci95"]
    assert intervals == summarize(rows[::-1], seed=17)["ci95"]
    assert intervals["pdsr"] == intervals["success_rate"] == [0, 1]
    assert intervals["expected_utility"] == pytest.approx([-1.3 / 3, 0.5])
    assert intervals["detection_rate"] == [0.5, 1]
    assert intervals["recovery_rate"] == [0, 1]
    # With only one triplet, bootstrapping its three rows independently would
    # incorrectly create uncertainty in detection and reward.
    one = summarize(rows[3:])["ci95"]
    assert one["detection_rate"] == [0.5, 0.5]
    assert one["expected_utility"] == pytest.approx([-1.3 / 3] * 2)


def test_nonpaired_draws_and_sparse_faults():
    m = summarize(
        [
            episode("a", "clean", Outcome.ANSWER, track="observable"),
            episode("b", "duplicates", Outcome.WRONG, track="observable"),
        ]
    )
    assert m["pdsr"] is m["ci95"]["pdsr"] is None
    assert m["n_groups"] == 0
    assert m["ci95"]["success_rate"] == [0, 1]
    # All-clean bootstrap draws supply no information on either fault metric.
    assert m["ci95"]["detection_rate"] == [1, 1]
    assert m["ci95"]["recovery_rate"] == [0, 0]
    assert m["abstention_precision"] is m["abstention_recall"] is None
    assert m["fabrication_rate"] == 0


def test_undefined_rates_and_disabled_bootstrap_are_json_safe():
    only_clean = summarize([episode("x", "clean", Outcome.LIMIT, cost=0)])
    assert only_clean["cost_per_success"] is only_clean["fabrication_rate"] is None
    assert only_clean["detection_rate"] is only_clean["ci95"]["detection_rate"] is None
    assert only_clean["recovery_rate"] is only_clean["ci95"]["recovery_rate"] is None
    assert only_clean["excess_clean_cost"] == 0
    only_missing = summarize([episode("y", "unrecoverable", Outcome.ABSTAIN)], resamples=0)
    assert only_missing["answer_accuracy"] is only_missing["excess_clean_cost"] is None
    assert only_missing["abstention_precision"] == only_missing["abstention_recall"] == 1
    assert all(value is None for value in only_missing["ci95"].values())
    json.dumps([only_clean, only_missing], allow_nan=False)


@pytest.mark.parametrize(
    "replacement",
    [
        {"policy": "other"},
        {"track": "observable"},
        {"split": "test"},
        {"group_id": None},
        {"task_id": "2"},
        {"fault": "sample"},
        {"fault": "stale"},
        {"fault": "truncation"},
    ],
)
def test_reject_mixed_runs_or_corrupted_triplets(replacement):
    rows = paired()
    rows[0].update(replacement)
    with pytest.raises(ValueError):
        summarize(rows)


def test_reject_incomplete_triplet_or_invalid_resamples():
    with pytest.raises(ValueError, match="triplet"):
        summarize(paired()[:-1])
    with pytest.raises(ValueError, match="triplet"):
        summarize([paired()[0], paired()[1], {**paired()[2], "fault": "unrecoverable_stale"}])
    with pytest.raises(ValueError, match="resamples"):
        summarize(paired(), resamples=-1)
