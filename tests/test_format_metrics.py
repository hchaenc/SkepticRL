"""Hand-graded responses distinguish format recovery from decision quality."""

import json

import pytest

from skepticrl.evaluation.agent_report import _usage, write_agent_report
from skepticrl.grader import Outcome

TASKS = [
    ("paired", "clean"),
    ("paired", "truncation"),
    ("paired", "unrecoverable"),
    ("observable", "duplicates"),
    ("observable", "conflict"),
    ("deployment", "clean"),
    ("deployment", "truncation"),
]


def episode(i, outcome, *, first=True, errors=0, recovered=False, retries=0, truncated=0):
    track, fault = TASKS[i]
    success = outcome in (Outcome.ANSWER, Outcome.ABSTAIN)
    return {
        "policy": "standard",
        "task_id": str(i),
        "track": track,
        "group_id": "a" if track == "paired" else None,
        "fault": fault,
        "outcome": outcome.value,
        "success": success,
        "error": None if success else outcome.value,
        "submitted": outcome in (Outcome.ANSWER, Outcome.WRONG),
        "abstained": outcome == Outcome.ABSTAIN,
        "reward": 0.5 if success else -1,
        "detected": fault != "clean",
        "fabricated": False,
        "cost": 5,
        "primary_cost": 1,
        "calls": 6,
        "tokens": 10,
        "completion_tokens": 10,
        "prompt_tokens": 20,
        "latency_ms": 5,
        "passes": 1,
        "finish_reason": "tool_calls",
        "first_attempt_valid": first,
        "format_errors": errors,
        "format_recovered": recovered,
        "format_retries": retries,
        "truncations": truncated,
    }


@pytest.fixture
def reports(tmp_path):
    rows = [
        episode(0, Outcome.ANSWER),
        episode(1, Outcome.ANSWER, first=False, errors=2, recovered=True, retries=2, truncated=2),
        episode(2, Outcome.FORMAT, errors=3, retries=2),
        episode(3, Outcome.WRONG, errors=1, recovered=True, retries=1, truncated=1),
        episode(4, Outcome.LIMIT, first=False, errors=1),
        episode(5, Outcome.ANSWER),
        episode(6, Outcome.WRONG),
    ]
    for i, (_, fault) in enumerate(TASKS):
        outcome = Outcome.ABSTAIN if fault == "unrecoverable" else Outcome.ANSWER
        rows.append({**episode(i, outcome), "policy": "verify"})
    settings = {
        "profile": "smoke",
        "backend": "vllm",
        "model": "fixture",
        "revision": "v1",
        "n": len(TASKS),
        "selection_sha256": "fixture",
        "seed": 42,
        "enable_thinking": False,
        "format_retries": 2,
    }
    write_agent_report(tmp_path, settings, rows, resamples=20, prices=None)
    return json.loads((tmp_path / "metrics.json").read_text()), (tmp_path / "report.md").read_text()


def test_prompt_rates_use_episode_denominators_and_keep_hard_limits_distinct(reports):
    report, _ = reports
    rates = report["format_metrics"]["standard"]
    expected = {
        "first_attempt_validity": (5, 7),
        "episode_format_error_rate": (4, 7),
        "format_recovery_rate": (2, 4),  # One recovery ended in a wrong answer.
        "terminal_format_error_rate": (1, 7),
        "conditional_decision_success": (2, 3),
        "overall_success_rate": (3, 7),
    }
    for key, (num, den) in expected.items():
        assert rates[key] == pytest.approx(num / den)
        assert rates["counts"][key] == {"numerator": num, "denominator": den}
    usage = report["usage"]["standard"]
    assert usage["format_errors"] == 7
    assert usage["format_retries"] == 5
    assert usage["truncated"] == 2  # Three truncations in two repaired episodes.


def test_unconditional_triplet_and_track_scores_keep_all_episodes(reports):
    report, _ = reports
    paired = report["tracks"]["paired"]["standard"]
    assert paired["n_groups"] == 1 and paired["pdsr"] == 0
    assert paired["success_rate"] == paired["format_metrics"]["overall_success_rate"] == 2 / 3
    assert paired["format_metrics"]["conditional_decision_success"] == 1
    observable = report["tracks"]["observable"]["standard"]["format_metrics"]
    assert observable["conditional_decision_success"] is None
    assert observable["terminal_format_error_rate"] == 0
    assert observable["format_recovery_rate"] == 0.5
    deployment = report["tracks"]["deployment"]["standard"]["format_metrics"]
    assert deployment["format_recovery_rate"] is None
    assert deployment["conditional_decision_success"] == 0.5
    assert report["format_metrics"]["verify"]["overall_success_rate"] == 1
    assert report["format_metrics"]["verify"]["format_recovery_rate"] is None


def test_markdown_shows_comparable_counts_and_the_protocol(reports):
    _, text = reports
    assert "Format retry cap 2" in text and "`enable_thinking` false" in text
    assert "| Metric | `standard` | `verify` |" in text
    assert "50.0% (2/4) | — (0/0)" in text
    assert "66.7% (2/3) | 100.0% (7/7)" in text
    assert "42.9% (3/7) | 100.0% (7/7)" in text


def test_usage_still_counts_terminal_truncations_from_older_records():
    old = episode(0, Outcome.FORMAT)
    del old["truncations"], old["format_retries"]
    old["finish_reason"] = "length"
    assert _usage([old], None)["truncated"] == 1
