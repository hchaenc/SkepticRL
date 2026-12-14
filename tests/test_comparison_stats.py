"""Small paired cohorts with known per-track denominators and contrasts."""

import json

import pytest

from skepticrl.evaluation.comparison import compare_prompt
from skepticrl.grader import Outcome


def cohort():
    examples = [
        ("paired", "a", "clean", Outcome.ANSWER),
        ("paired", "a", "truncation", Outcome.ANSWER),
        ("paired", "a", "unrecoverable", Outcome.ABSTAIN),
        ("paired", "b", "clean", Outcome.ANSWER),
        ("paired", "b", "stale", Outcome.WRONG),
        ("paired", "b", "unrecoverable_stale", Outcome.PREMATURE),
        ("observable", None, "conflict", Outcome.ANSWER),
        ("observable", None, "duplicates", Outcome.WRONG),
        ("observable", None, "clean", Outcome.WRONG),
        ("deployment", None, "clean", Outcome.WRONG),
        ("deployment", None, "unrecoverable", Outcome.ABSTAIN),
        ("deployment", None, "stale", Outcome.ANSWER),
    ]
    return [
        {
            "task_id": f"task{i}",
            "track": track,
            "group_id": group,
            "fault": fault,
            "policy": "standard",
            "split": "dev",
            "outcome": outcome.value,
            "success": outcome in (Outcome.ANSWER, Outcome.ABSTAIN),
            "reward": {Outcome.ANSWER: 0.75, Outcome.ABSTAIN: 0.5}.get(outcome, -1),
            "cost": i,
            "format_errors": 3 if i == 9 else 0,
            "truncations": 2 if i == 9 else 0,
            "prompt_tokens": 10 * i,
            "completion_tokens": 2 * i,
            "behavior": {
                "verification_rate": i <= 4,
                "cursor_error_rate": i == 2,
                "pagination_completion_rate": i == 1 if i <= 3 else None,
            },
        }
        for i, (track, group, fault, outcome) in enumerate(examples, start=1)
    ]


def test_prompt_denominators_and_track_specific_estimates():
    stats = compare_prompt({"a": cohort(), "b": cohort()}, resamples=0)
    s = stats["arms"]["a"]
    assert s["n"] == 12 and s["n_deployment"] == 3
    assert s["expected_utility"] == pytest.approx((-1 + 0.5 + 0.75) / 3)
    assert s["mean_cost"] == 6.5
    assert s["mean_prompt_tokens"] == 65 and s["mean_completion_tokens"] == 13
    for k, (num, den) in {
        "success_rate": (7, 12),
        "pdsr": (1, 2),
        "recovery_rate": (1, 2),
        "abstention_recall": (2, 3),
        "format_error_rate": (1, 12),
        "conditional_decision_success": (7, 11),
        "truncation_rate": (1, 12),
        "verification_rate": (4, 12),
        "cursor_error_rate": (1, 12),
        "pagination_completion_rate": (1, 3),
    }.items():
        assert s[k] == num / den
        assert s["counts"][k] == {"numerator": num, "denominator": den}
    assert all(v is None for v in s["ci95"].values())
    assert all(v is None for v in stats["pairs"][0]["ci95"].values())


def test_unobserved_metrics_are_null_including_contrasts():
    a, b = cohort(), cohort()
    for arm in a, b:
        for r in arm:
            if r["track"] == "observable":
                r["fault"] = "clean"
    for r in b:
        r["behavior"]["pagination_completion_rate"] = None
    result = compare_prompt({"A": a, "B": b}, resamples=5)
    for k in ("recovery_rate", "pagination_completion_rate"):
        assert result["arms"]["B"][k] is None
        assert result["arms"]["B"]["counts"][k] == {"numerator": 0, "denominator": 0}
        assert result["pairs"][0]["delta"][k] is None
    json.dumps(result, allow_nan=False)


def test_right_minus_left_by_task_id_all_arm_pairs():
    a, b = cohort(), cohort()
    # Lose one complete triplet, but gain two observable successes.
    b[0].update(success=False, outcome=Outcome.WRONG, reward=-1)
    for r in b[7:9]:
        r.update(success=True, outcome=Outcome.ANSWER, reward=0.75)
    result = compare_prompt({"L": a, "R": b[::-1], "C": cohort()}, resamples=70)
    assert result == compare_prompt({"L": a[::-1], "R": b, "C": a}, resamples=70)
    pairs = result["pairs"]
    assert [(p["left"], p["right"]) for p in pairs] == [("L", "R"), ("L", "C"), ("R", "C")]
    first, same, reverse = pairs
    assert [first[k] for k in ("wins", "losses", "both_success", "both_failure")] == [2, 1, 6, 3]
    assert first["delta"]["pdsr"] == -0.5
    assert first["delta"]["success_rate"] == pytest.approx(1 / 12)
    assert first["delta"]["recovery_rate"] == 0.5
    assert first["delta"]["expected_utility"] == 0
    assert all(x == 0 for x in same["delta"].values())
    assert reverse["wins"] == 1 and reverse["losses"] == 2
    assert reverse["ci95"]["pdsr"] == [0, 1]


def test_each_draw_preserves_tracks_and_whole_triplets():
    # One unit per track. Independent row resampling would invent variability.
    a = [cohort()[i] for i in (3, 4, 5, 6, 10)]
    b = [dict(r) for r in a]
    b[1].update(success=True, outcome=Outcome.ANSWER, reward=0.75)
    result = compare_prompt({"L": a, "R": b}, resamples=200)
    assert result["arms"]["L"]["ci95"] == {
        "success_rate": [3 / 5] * 2,
        "mean_cost": [(4 + 5 + 6 + 7 + 11) / 5] * 2,
        "expected_utility": [0.5] * 2,
        "pdsr": [0] * 2,
    }
    assert result["pairs"][0]["ci95"]["success_rate"] == pytest.approx([0.2, 0.2])


def test_paired_draws_cancel_shared_variance():
    a = cohort()
    b = [dict(r, cost=r["cost"] + 1, reward=r["reward"] - 0.25) for r in a]
    result = compare_prompt({"a": a, "b": b}, seed=55, resamples=300)
    # Marginal CIs are wide; every within-draw contrast is exactly constant.
    for lo, hi in result["arms"]["a"]["ci95"].values():
        assert hi > lo
    ci = result["pairs"][0]["ci95"]
    assert ci["success_rate"] == ci["pdsr"] == [0, 0]
    assert ci["mean_cost"] == pytest.approx([1, 1])
    assert ci["expected_utility"] == pytest.approx([-0.25, -0.25])


@pytest.mark.parametrize(
    "change",
    [
        {"task_id": "task2"},
        {"task_id": "other"},
        {"fault": "stale"},
        {"group_id": "b"},
        {"risk": 0.01},
        {"split": "test"},
        {"policy": "verify"},
    ],
)
def test_reject_mismatched_or_duplicate_rows(change):
    b = cohort()
    b[0].update(change)
    with pytest.raises(ValueError):
        compare_prompt({"a": cohort(), "b": b})


def test_reject_incomplete_cohorts_and_invalid_draws():
    a = cohort()
    with pytest.raises(ValueError, match="triplet"):
        compare_prompt({"a": a[1:], "b": a[1:]})
    with pytest.raises(ValueError, match="tracks"):
        compare_prompt({"a": a[:-3], "b": a[:-3]})
    with pytest.raises(ValueError, match="Mismatched"):
        compare_prompt({"a": a, "b": a[:-1]})
    with pytest.raises(ValueError, match="arms"):
        compare_prompt({"a": a})
    for draws in (-4, 1, False, 2.1):
        with pytest.raises(ValueError, match="resamples"):
            compare_prompt({"a": a, "b": a}, resamples=draws)
