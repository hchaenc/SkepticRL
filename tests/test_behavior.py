"""Post-hoc counting tests with actual environment receipts and final grades."""

import json

import pytest

from skepticrl import make
from skepticrl.evaluation.behavior import BEHAVIOR_LABELS, behavior_flags, behavior_metrics
from skepticrl.policies import run_policy


def call(env, name, **args):
    return env.step({"name": name, "arguments": args}, schema_validated=True)["observation"]


def answer(env, page):
    result = call(env, "compute", handle=page["handle"], op="sum")
    return {
        "name": "submit_answer",
        "arguments": {"value": result["value"], "evidence_handle": result["handle"]},
    }


def test_pages_must_finish_separately_even_after_one_source_reaches_its_end():
    env = make(fault="clean", visible=205, budget=40)
    filters = env.reset()["filters"]
    main = call(env, "query_orders", filters=filters)
    backup = call(env, "query_replica", filters=filters)
    call(env, "query_orders", filters=filters)  # Same page under a new handle.
    flags = behavior_flags(env.trace)
    assert flags["page_followup_rate"] is False
    assert flags["pagination_completion_rate"] is False
    main = call(env, "query_orders", filters=filters, cursor=main["next_cursor"])
    call(env, "query_orders", filters=filters, cursor=main["next_cursor"])
    flags = behavior_flags(env.trace)
    assert flags["page_followup_rate"] is True
    assert flags["pagination_completion_rate"] is False
    backup = call(env, "query_replica", filters=filters, cursor=backup["next_cursor"])
    assert behavior_flags(env.trace)["pagination_completion_rate"] is False
    call(env, "query_replica", filters=filters, cursor=backup["next_cursor"])
    call(env, "query_replica", filters=filters)  # Reopening does not erase previous reads.
    assert behavior_flags(env.trace)["pagination_completion_rate"] is True


def test_replica_alone_can_expose_an_unfinished_page():
    env = make(fault="stale", visible=100, missing=1)
    filters = env.reset()["filters"]
    call(env, "query_orders", filters=filters)
    call(env, "query_replica", filters=filters)
    flags = behavior_flags(env.trace)
    assert flags["replica_read_rate"]
    assert flags["pagination_completion_rate"] is False


@pytest.mark.parametrize("cursor", ["orders:100", "replica:100"])
def test_unknown_and_cross_source_cursors_are_failed_attempts(cursor):
    env = make(fault="clean", visible=150)
    filters = env.reset()["filters"]
    call(env, "query_orders", filters=filters)
    call(env, "query_replica", filters=filters, cursor=cursor)
    flags = behavior_flags(env.trace)
    assert flags["cursor_error_rate"]
    assert not flags["replica_read_rate"]
    assert flags["page_followup_rate"] is False
    assert flags["pagination_completion_rate"] is False


def test_blocked_calls_do_not_count_as_reads_or_cursor_errors():
    env = make(fault="clean", visible=110, budget=1)
    filters = env.reset()["filters"]
    page = call(env, "query_orders", filters=filters)
    call(env, "query_orders", filters=filters, cursor=page["next_cursor"])
    call(env, "query_replica", filters=filters)
    call(env, "count_orders", filters=filters)
    call(env, "get_metadata")
    flags = behavior_flags(env.trace)
    assert all(v in (False, None) for v in flags.values())
    assert flags["pagination_completion_rate"] is False
    assert flags["verification_rate"] is False


@pytest.mark.parametrize("source", [{}, {"source": "orders"}])
def test_joint_verification_requires_an_independent_count_and_primary_metadata(source):
    env = make(fault="clean", visible=100)
    filters = env.reset()["filters"]
    call(env, "get_metadata", source="replica")
    call(env, "count_orders", filters=filters)
    flags = behavior_flags(env.trace)
    assert flags["count_check_rate"] and not flags["freshness_check_rate"]
    assert not flags["verification_rate"]
    call(env, "get_metadata", **source)
    flags = behavior_flags(env.trace)
    assert flags["freshness_check_rate"] and flags["verification_rate"]
    assert flags["pagination_completion_rate"] is None
    assert flags["page_followup_rate"] is None


def test_review_with_new_evidence_corrects_a_failed_draft():
    env = make(fault="clean", visible=110)
    filters = env.reset()["filters"]
    page = call(env, "query_orders", filters=filters)
    draft = answer(env, page)
    env.review(draft, generated_tokens=1)
    second = call(env, "query_orders", filters=filters, cursor=page["next_cursor"])
    merged = call(env, "merge", handles=[page["handle"], second["handle"]])
    env.step(answer(env, merged))
    trace = json.loads(json.dumps(env.trace))
    flags = behavior_flags(trace, draft_success=False)
    assert flags["correction_rate"] is True and flags["regression_rate"] is None
    assert flags["review_evidence_rate"] and not flags["draft_copy_rate"]
    assert behavior_flags(trace)["correction_rate"] is None


@pytest.mark.parametrize("correct", [True, False])
def test_repeating_reads_and_computation_does_not_supply_new_evidence(correct):
    env = make(fault="clean", visible=100 if correct else 150)
    filters = env.reset()["filters"]
    page = call(env, "query_orders", filters=filters)
    draft = answer(env, page)
    call(env, "get_metadata")
    call(env, "count_orders", filters=filters)
    env.review(draft, generated_tokens=1)
    call(env, "get_metadata", source="orders")
    call(env, "count_orders", filters=filters)
    answer(env, call(env, "query_orders", filters=filters))
    env.step(draft)
    flags = behavior_flags(env.trace, draft_success=correct)
    assert flags["review_evidence_rate"] is False
    assert flags["draft_copy_rate"] is True
    assert flags["correction_rate"] is (None if correct else False)
    assert flags["regression_rate"] is (False if correct else None)


def test_terminal_error_after_review_counts_as_regression():
    env = make(fault="clean", visible=100)
    page = call(env, "query_orders", filters=env.reset()["filters"])
    env.review(answer(env, page), generated_tokens=1)
    call(env, "get_metadata")
    env.reject_format(generated_tokens=1, retry=False)
    flags = behavior_flags(env.trace, draft_success=True)
    assert flags["review_evidence_rate"] and flags["regression_rate"]
    assert not flags["draft_copy_rate"] and flags["correction_rate"] is None


def test_no_review_if_draft_hits_call_cap():
    env = make(fault="clean", visible=100, max_tool_calls=3)
    page = call(env, "query_orders", filters=env.reset()["filters"])
    env.review(answer(env, page), generated_tokens=1)
    flags = behavior_flags(env.trace, draft_success=True)
    assert flags["review_evidence_rate"] is None and flags["draft_copy_rate"] is None
    assert flags["regression_rate"] is None


def test_aggregate_uses_eligible_episode_counts_and_omits_unmeasured_rows():
    rows = [{}, {"behavior": None}, {"behavior": behavior_flags([])}]
    empty = behavior_metrics(rows)
    assert all(empty[key] is None for key in BEHAVIOR_LABELS)
    assert empty == behavior_metrics([])
    for visible, policy in [(100, "direct"), (150, "verify")]:
        env = make(fault="clean", visible=visible)
        run_policy(env, policy)
        rows.append({"behavior": behavior_flags(env.trace)})
    metrics = behavior_metrics(rows)
    assert set(rows[-1]["behavior"]) == set(BEHAVIOR_LABELS)
    assert metrics["counts"]["verification_rate"] == {"numerator": 1, "denominator": 2}
    assert metrics["verification_rate"] == 0.5
    assert metrics["counts"]["pagination_completion_rate"] == {"numerator": 1, "denominator": 1}
    assert metrics["correction_rate"] is None
    assert metrics["counts"]["correction_rate"] == {"numerator": 0, "denominator": 0}
