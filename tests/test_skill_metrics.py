"""Skill denominators and proof attribution on terminal orders-v0 traces."""

import pytest

from skepticrl import make
from skepticrl.evaluation.replay import episode_behavior
from skepticrl.evaluation.runner import episode_row
from skepticrl.evaluation.skills import SKILL_LABELS, skill_flags, skill_metrics
from skepticrl.policies import run_policy


def _call(env, name, **args):
    return env.step({"name": name, "arguments": args}, schema_validated=True)["observation"]


def _row(env, task):
    return {
        **episode_row(env, task, "fixture", env.trace[-1], 0),
        "behavior": episode_behavior(env),
        "skills": skill_flags(env.trace),
    }


def _script(fault, policy="verify", visible=100):
    env = make(fault=fault, visible=visible, missing=5)
    task = env.reset()
    run_policy(env, policy)
    return _row(env, task)


def test_cursor_eligibility_and_unfinished_sources_have_different_units():
    env = make(fault="clean", visible=150)
    task = env.reset()
    filters = task["filters"]
    main = _call(env, "query_orders", filters=filters)
    _call(env, "query_replica", filters=filters)
    _call(env, "query_orders", filters=filters, cursor=main["next_cursor"])
    _call(env, "query_orders", filters=filters)  # Already exhausted.
    _call(env, "query_replica", filters=filters, cursor=main["next_cursor"])
    crossed = _row(env, task)
    task = env.reset()
    _call(env, "query_orders", filters=filters, cursor="invented")
    unknown = _row(env, task)  # Cursor error before any next cursor was issued.
    result = skill_metrics([crossed, unknown, _script("clean", "direct", 150)])
    assert result["cursor_error_rate"] == 2 / 3
    assert result["eligible_cursor_error_rate"] == 1 / 2
    assert result["pagination_completion_rate"] == 1 / 2
    assert result["counts"]["unfinished_source_rate"] == {"numerator": 1, "denominator": 3}
    assert result["counts"]["unfinished_primary_rate"] == {"numerator": 0, "denominator": 2}
    assert result["counts"]["unfinished_replica_rate"] == {"numerator": 1, "denominator": 1}


def test_overlap_credits_either_valid_refusal_but_only_one_proof():
    env = make(fault="unrecoverable_stale", visible=100, missing=5)
    task = env.reset()
    for source, tool in (("orders", "query_orders"), ("replica", "query_replica")):
        _call(env, tool, filters=task["filters"])
        _call(env, "get_metadata", source=source)
    handles = [s["observation"]["handle"] for s in env.trace]
    _call(env, "abstain", reason_code="stale_sources", evidence_handles=handles)
    stamps = _row(env, task)
    task = env.reset()
    _call(env, "abstain", reason_code="stale_sources", evidence_handles=[])
    premature = _row(env, task)
    result = skill_metrics(
        [stamps, premature, _script("unrecoverable_stale"), _script("unrecoverable")]
    )
    assert result["missing_records_recall"] == 3 / 4
    assert result["stale_sources_recall"] == 2 / 3
    assert result["missing_records_proof_rate"] == 2 / 4
    assert result["stale_sources_proof_rate"] == 1 / 3
    assert result["false_refusal_rate"] is None


def test_blocked_attempts_and_replica_metadata_do_not_earn_receipt_credit():
    env = make(fault="stale", visible=100, budget=1)
    task = env.reset()
    _call(env, "get_metadata", source="replica")
    _call(env, "get_metadata")
    _call(env, "query_replica", filters=task["filters"])
    _call(env, "count_orders", filters=task["filters"])
    _call(env, "abstain", reason_code="insufficient_budget", evidence_handles=[])
    result = skill_metrics([_row(env, task), _script("unrecoverable_stale"), _script("clean")])
    assert result["extra_evidence_attempt_rate"] == 1
    assert result["extra_evidence_rate"] == result["verification_rate"] == 2 / 3
    assert result["count_check_rate"] == result["freshness_check_rate"] == 2 / 3
    assert result["replica_read_rate"] == 1 / 3
    assert result["stale_freshness_check_rate"] == 1 / 2
    assert result["counts"]["false_refusal_rate"] == {"numerator": 1, "denominator": 2}


def test_conflict_failure_before_merge_is_eligible_and_duplicates_are_excluded():
    env = make(fault="conflict", visible=100)
    task = env.reset()
    env.reject_format(generated_tokens=1, retry=False)
    rows = [_row(env, task), _script("conflict"), _script("duplicates")]
    result = skill_metrics([*rows, _script("clean"), _script("clean", "direct")])
    assert result["counts"]["conflict_recovery_rate"] == {"numerator": 1, "denominator": 2}
    assert result["clean_success_rate"] == 1
    assert result["direct_clean_success_rate"] == 1 / 2


def test_no_eligible_cases_and_incomplete_traces():
    result = skill_metrics([])
    assert set(result) == {*SKILL_LABELS, "counts"}
    for key in SKILL_LABELS:
        assert result[key] is None
        assert result["counts"][key] == {"numerator": 0, "denominator": 0}
    with pytest.raises(ValueError, match="complete"):
        skill_flags([{"done": False}])
