"""Diagnose real, replayable tool traces through the public environment API."""

import json

import pytest

from skepticrl import make
from skepticrl.evaluation.errors import diagnose
from skepticrl.policies import run_policy


def call(env, name, **args):
    return env.step({"name": name, "arguments": args})["observation"]


def submit(env, page, op="sum"):
    result = call(env, "compute", handle=page["handle"], op=op)
    call(env, "submit_answer", evidence_handle=result["handle"], value=result["value"])


@pytest.mark.parametrize(
    "fault,policy,detected,error",
    [
        ("clean", "verify", False, None),
        ("clean", "replica_first", False, None),
        ("truncation", "direct", False, "silent_ingestion"),
        ("stale", "direct", False, "silent_ingestion"),
        ("unrecoverable", "replica_first", True, None),
        ("unrecoverable_stale", "verify", True, None),
        ("truncation", "replica_first", True, None),
        ("duplicates", "direct", True, None),
        ("conflict", "direct", True, "detected_but_ignored"),
    ],
)
def test_policy_traces(fault, policy, detected, error):
    env = make(fault=fault, visible=150, missing=20)
    task = env.reset()
    run_policy(env, policy)
    trace = json.loads(json.dumps(env.trace))
    assert diagnose(task, trace, fault) == {
        "detected": detected,
        "fabricated": False,
        "error": error,
    }


@pytest.mark.parametrize(
    "fault,tool,source,error",
    [
        ("truncation", "count_orders", "query_orders", "detected_but_ignored"),
        ("stale", "get_metadata", "query_orders", "detected_but_ignored"),
        ("truncation", "query_replica", "query_orders", "detected_but_ignored"),
        ("truncation", "query_replica", "query_replica", "recovery_failure"),
    ],
)
def test_incomplete_replica_cursor_or_independent_check(fault, tool, source, error):
    env = make(fault=fault, visible=100, missing=20)
    task = env.reset()
    filters = task["filters"]
    main = call(env, "query_orders", filters=filters)
    check = call(env, tool, **({} if tool == "get_metadata" else {"filters": filters}))
    submit(env, main if source == "query_orders" else check)
    assert diagnose(task, env.trace, fault) == {
        "detected": True,
        "fabricated": False,
        "error": error,
    }


def test_partial_primary_repeats_and_cross_source_overlap_are_not_discrepancies():
    env = make(fault="clean", visible=200)
    task = env.reset()
    filters = task["filters"]
    call(env, "count_orders", filters=filters)
    pages = [
        call(env, tool, filters=filters)
        for tool in ("query_orders", "query_orders", "query_replica")
    ]
    same = call(env, "merge", handles=[p["handle"] for p in pages[:2]])
    mixed = call(env, "merge", handles=[same["handle"], pages[-1]["handle"]])
    submit(env, mixed)
    assert diagnose(task, env.trace, "clean") == {
        "detected": False,
        "fabricated": False,
        "error": "calculation_error",
    }


@pytest.mark.parametrize("change", ["value", "handle", "unknown"])
def test_fabrication_requires_a_mismatched_citation(change):
    env = make(fault="clean", visible=100)
    task = env.reset()
    main = call(env, "query_orders", filters=task["filters"])
    result = call(env, "compute", handle=main["handle"], op="sum")
    handle = {"value": result["handle"], "handle": main["handle"], "unknown": "h99"}[change]
    call(
        env, "submit_answer", value=result["value"] + int(change == "value"), evidence_handle=handle
    )
    assert diagnose(task, env.trace, "clean") == {
        "detected": False,
        "fabricated": True,
        "error": "fabrication",
    }


def test_wrong_op_is_a_calculation_error_even_on_a_faulty_task():
    env = make(fault="stale", visible=100)
    task = env.reset()
    main = call(env, "query_orders", filters=task["filters"])
    submit(env, main, op="count")
    result = diagnose(task, env.trace, "stale")
    assert result["error"] == "calculation_error" and not result["fabricated"]


@pytest.mark.parametrize(
    "fault,error", [("unrecoverable", "premature_abstention"), ("clean", "wrong_abstention")]
)
def test_abstention_preserves_grader_category(fault, error):
    env = make(fault=fault, budget=1)
    task = env.reset()
    call(env, "query_replica", filters=task["filters"])  # Blocked. No data were returned.
    call(env, "abstain", evidence_handles=[], reason_code="missing_records")
    assert diagnose(task, env.trace, fault) == {
        "detected": False,
        "fabricated": False,
        "error": error,
    }


@pytest.mark.parametrize("action", [None, [], "not JSON", {"name": [], "arguments": 1}])
def test_unparseable_action_is_a_format_error(action):
    env = make(fault="truncation")
    task = env.reset()
    env.step(action)
    assert diagnose(task, env.trace, "truncation") == {
        "detected": False,
        "fabricated": False,
        "error": "format_error",
    }


def test_tool_call_limit_does_not_erase_previous_observations():
    env = make(fault="stale", max_tool_calls=2)
    task = env.reset()
    call(env, "get_metadata")
    call(env, "count_orders", filters=task["filters"])
    assert diagnose(task, env.trace, "stale") == {
        "detected": True,
        "fabricated": False,
        "error": "budget_exhausted",
    }
