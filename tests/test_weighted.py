"""Weighted SFT is a pair-level review rule, separate from GRPO readiness."""

import pytest

from skepticrl.evaluation.weighted import weighted_decision

DESIGN = {"backend": "vllm", "profile": "remaining", "tasks_by_track": {"deployment": 450}}


def _arm(high, fault, rescue):
    return {
        "status": "review_required",
        "tracks": {
            "deployment": {
                "n_tasks": 450,
                "n_rollouts": 3600,
                "signals": {
                    "high": {
                        "all": {"direct_and_checked": {"numerator": high, "denominator": 135}},
                        "fault": {
                            "direct_and_checked": {"numerator": fault, "denominator": 75},
                            "verification_rescue_rate": {"numerator": rescue, "denominator": 75},
                        },
                    }
                },
            }
        },
    }


@pytest.mark.parametrize(
    ("left", "right", "status"),
    [
        ((14, 8, 8), (0, 0, 0), "retain_primary"),
        ((15, 15, 7), (14, 10, 8), "retain_primary"),
        ((13, 8, 8), (17, 7, 7), "review_weighted"),
        ((0, 0, 0), (0, 0, 0), "review_weighted"),
        ((13, 8, 7), (0, 0, 0), "review_execution"),
        ((20, 20, 0), (14, 8, 0), "review_execution"),
    ],
)
def test_boundary_and_execution_veto(left, right, status):
    arms = {"full": _arm(*left), "selective": _arm(*right), "base": {"status": "diagnostic_only"}}
    result = weighted_decision(DESIGN, arms)
    assert result["status"] == status
    assert result["eligible"] is (status == "review_weighted")
    assert result["manual_skill_review_required"]
    assert result["coverage"]["full"]["high_fault_both"] == left[1]
    assert arms["full"]["status"] == "review_required"


def test_diagnostics_and_unpaired_cannot_trigger_weighted():
    pair = dict.fromkeys(("full", "selective"), _arm(0, 0, 0))
    for design, arms in (
        ({**DESIGN, "backend": "mock"}, pair),
        ({**DESIGN, "profile": "smoke"}, pair),
        ({**DESIGN, "tasks_by_track": {"deployment": 10}}, pair),
        (DESIGN, {"full": pair["full"]}),
        (DESIGN, {"base": pair["full"]}),
        (DESIGN, {**pair, "selective": {"status": "diagnostic_only"}}),
    ):
        assert weighted_decision(design, arms) == {"status": "diagnostic_only", "eligible": None}


@pytest.mark.parametrize("bad", [(14, 7, 8), (14, 15, 7), (70, 0, 0), (136, 75, 9), (1, 1, True)])
def test_reject_impossible_counts(bad):
    with pytest.raises(ValueError):
        weighted_decision(DESIGN, {"full": _arm(*bad), "selective": _arm(0, 0, 0)})


def test_no_partial_cohort():
    arm = _arm(1, 1, 0)
    arm["tracks"]["deployment"]["n_rollouts"] -= 1
    with pytest.raises(ValueError, match="Incomplete"):
        weighted_decision(DESIGN, {"full": _arm(0, 0, 0), "selective": arm})
