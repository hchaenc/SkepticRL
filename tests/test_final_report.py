"""Synthetic fixtures for the final report. No benchmark files or model weights."""

import json
from copy import deepcopy
from itertools import combinations

import pytest

from skepticrl.agents.compact_plan import RISK_LEVELS
from skepticrl.benchmark.store import encode
from skepticrl.evaluation import final_report
from skepticrl.evaluation.behavior import BEHAVIOR_LABELS
from skepticrl.grader import Outcome
from skepticrl.training.decision_plan import ORIGINAL_TEST


@pytest.fixture
def panels():
    rows = []
    for number, (track, fault) in enumerate(
        [
            ("paired", "clean"),
            ("paired", "truncation"),
            ("paired", "unrecoverable"),
            ("observable", "conflict"),
            ("deployment", "stale"),
            ("deployment", "clean"),
        ]
    ):
        refused = fault == "unrecoverable"
        rows.append(
            {
                "task_id": f"private-case-{number}",
                "group_id": "private-group" if track == "paired" else None,
                "policy": "standard",
                "track": track,
                "split": "dev",
                "risk": 0.01 if fault == "clean" else 0.8,
                "fault": fault,
                "outcome": Outcome.ABSTAIN if refused else Outcome.ANSWER,
                "abstained": refused,
                "success": True,
                "first_move": "compute",
                "reward": 0.5 if track == "deployment" else 0.125,
                "cost": 1,
                "behavior": dict.fromkeys(BEHAVIOR_LABELS, False),
                "skills": {
                    "any_check": False,
                    "proof": "missing_records" if refused else None,
                    "extra_evidence_attempt_rate": False,
                    "unfinished_replica_rate": None,
                    "unfinished_primary_rate": None,
                },
                "format_errors": 0,
                "format_recovered": False,
                "first_attempt_valid": True,
                "truncations": 0,
                "completion_tokens": 10,
            }
        )
    # Reverse insertion order to exercise signs independently of serialization.
    episodes = {name: deepcopy(rows) for name in reversed(ORIGINAL_TEST)}
    for row in episodes["adaptive_plus"]:
        row.update(policy="adaptive_plus", reward=0.875)
    for i in (1, 4, 5):
        episodes["paired_step_3"][i].update(success=False, outcome=Outcome.WRONG, reward=-0.25)
    decisions = {
        name: [
            {
                "task_id": f"private-history-{i}",
                "failure_rate": risk,
                "checked": checked,
                "outcome": "count_orders" if checked else "invalid" if i else "compute",
            }
            for i in range(2)
            for risk in RISK_LEVELS
            for checked in [risk == 0.80 and name != "paired_step_3" or i == 0 and risk == 0.10]
        ]
        for name in ORIGINAL_TEST
    }
    return episodes, decisions


def test_signed_paired_estimates_and_public_smoke_report(panels):
    result = final_report.summarize(*panels)
    assert (result["resamples"], result["bootstrap_seed"]) == (1000, 42)
    pairs = {(p["left"], p["right"]): p for p in result["pairs"]}
    assert list(pairs) == list(combinations(ORIGINAL_TEST, 2))
    grpo = pairs["full", "paired_step_3"]
    assert grpo["delta"]["expected_utility"] == -0.75
    assert grpo["ci95"]["expected_utility"] == [-0.75, -0.75]
    assert grpo["ci95"]["pdsr"] == [-1, -1]
    assert grpo["ci95"]["success_rate"] == [-0.5, -0.5]
    assert pairs["full", "adaptive_plus"]["delta"]["expected_utility"] == 0.375
    assert len(result["skill_pairs"]) == 6
    assert result["arms"]["full"]["risk_bands"]["high"]["n"] == 1
    assert result["arms"]["full"]["counts"]["recovery_rate"] == {"numerator": 1, "denominator": 1}
    result.update(profile="smoke", backend="mock", complete_sha256="f" * 64)
    report = final_report.markdown(result)
    assert "SMOKE" in report and "MOCK" in report and "ID Test" not in report
    assert "Paired GRPO step 3 − Full 238 utility** · -0.7500" in report
    assert "Adaptive+ − Full 238 | +0.3750" in report
    assert "2 paired histories" in report
    assert "private-" not in report and b"private-" not in encode(result)
    assert report == final_report.markdown(json.loads(encode(result)))


def test_risk_intervals_share_histories_across_models_and_levels(panels):
    episodes, decisions = panels
    for name, rows in decisions.items():
        # Heterogeneous outcomes, identical (+1 or 0) shifts at both endpoints per history.
        rows[0].update(
            checked=name == "full", outcome="count_orders" if name == "full" else "compute"
        )
        rows[2].update(
            checked=name == "full", outcome="count_orders" if name == "full" else "compute"
        )
        rows[5].update(checked=False, outcome="invalid")
    result = final_report.summarize(episodes, decisions)
    full = result["risk"]["full"]
    assert full["tasks"] == 2
    assert full["by_risk"][0]["counts"]["invalid"] == 1
    assert full["checked_low"] == full["checked_high"] == 0.5
    assert full["intervals"]["high_minus_low"] == full["ci95"] == [0, 0]
    pairs = {(p["left"], p["right"]): p for p in result["risk_pairs"]}
    assert list(pairs) == list(combinations(ORIGINAL_TEST, 2))
    grpo = pairs["full", "paired_step_3"]
    assert grpo["ci95"]["high_minus_low"] == [0, 0]
    assert grpo["ci95"]["checked_middle"] == [0, 0]
    assert grpo["delta"]["checked_low"] == -0.5
    assert grpo["ci95"]["checked_high"] == [-1, 0]


def test_misalignment_and_invalid_decisions_block_publication(panels):
    episodes, decisions = panels
    with pytest.raises(ValueError, match="five locked"):
        final_report.summarize(episodes, {"base": decisions["base"]})
    for field, value in [
        ("task_id", "changed"),
        ("policy", "adaptive_plus"),
        ("risk", 0.5),
        ("cost", float("nan")),
    ]:
        rows = deepcopy(episodes)
        rows["full"][0][field] = value
        with pytest.raises(ValueError):
            final_report.summarize(rows, decisions)
    for field, value in [("task_id", "changed"), ("failure_rate", 0.80), ("checked", True)]:
        rows = deepcopy(decisions)
        rows["full"][0][field] = value
        with pytest.raises(ValueError):
            final_report.summarize(episodes, rows)
    decisions["base"] *= 2
    with pytest.raises(ValueError, match="distinct"):
        final_report.summarize(episodes, decisions)
