"""Teachers operate on the same public task and tool receipts as the student."""

from collections import Counter

import pytest

from skepticrl import make, make_triplet, run_policy
from skepticrl.agents.schemas import validate_action
from skepticrl.training import plan_cases
from skepticrl.training.teachers import TEACHERS, teacher_actions


def play(env, teacher="freshness"):
    task = env.reset()
    plan = teacher_actions(task, teacher)
    action = next(plan)
    while True:
        validate_action(action, task["op"], tool_version="clarified")
        result = env.step(action, schema_validated=True)
        if result["done"]:
            return result["info"]
        action = plan.send(result["observation"])


def test_freshness_covers_both_proofs_on_the_balanced_sample():
    outcomes = Counter()
    for case in plan_cases("sft", 120):
        env = make(**case.options)
        reference = run_policy(env, "verify")["info"]
        info = play(env)
        assert info["success"] and info["execution_cost"] <= reference["execution_cost"]
        assert all("error" not in step["observation"] for step in env.trace)
        final = env.trace[-1]["action"]
        outcomes[final["arguments"].get("reason_code", final["name"])] += 1
    assert outcomes == {"submit_answer": 80, "missing_records": 20, "stale_sources": 20}


@pytest.mark.parametrize("teacher", TEACHERS)
def test_equal_public_prefixes_get_the_same_first_decision(teacher):
    prefixes = []
    for env in make_triplet(fault="stale", visible=190, missing=60):
        task = env.reset()
        plan = teacher_actions(task, teacher)
        action = next(plan)
        prefix = [task]
        while action["name"] in ("query_orders", "merge"):
            observation = env.step(action)["observation"]
            prefix.extend([action, observation])
            action = plan.send(observation)
        prefixes.append([*prefix, action])
    assert prefixes[0] == prefixes[1] == prefixes[2]


@pytest.mark.parametrize("teacher", ["direct", "verify", "adaptive_plus"])
def test_reused_rule_preserves_decisions_and_omits_first_cursor(teacher):
    env = make(fault="unrecoverable_stale", failure_rate=0.8, visible=180, missing=32)
    reference = run_policy(env, teacher)
    expected = [s["action"] for s in env.trace]
    for action in expected:
        if action["arguments"].get("cursor") is None:
            action["arguments"].pop("cursor", None)
    assert play(env, teacher) == reference["info"]
    assert [s["action"] for s in env.trace] == expected


@pytest.mark.parametrize(
    "fault,reason,checks",
    [
        ("unrecoverable", "missing_records", ["orders"]),
        ("unrecoverable_stale", "stale_sources", ["orders", "replica"]),
    ],
)
def test_refusal_proof_uses_observed_dates_or_count(fault, reason, checks):
    env = make(fault=fault, budget="tight", count_cost=1, visible=210, missing=10)
    assert play(env)["success"]
    sources = []
    receipts = []
    for step in env.trace:
        name = step["action"]["name"]
        if name == "get_metadata":
            sources.append(step["action"]["arguments"]["source"])
        if name in ("merge", "get_metadata", "count_orders"):
            if name == "get_metadata" and reason == "missing_records":
                continue
            receipts.append(step["observation"]["handle"])
    assert sources == checks
    assert ("count_orders" in [s["action"]["name"] for s in env.trace]) == (len(checks) == 1)
    assert env.trace[-1]["action"]["arguments"] == {
        "reason_code": reason,
        "evidence_handles": receipts,
    }


@pytest.mark.parametrize("fault", ["stale", "conflict", "truncation"])
def test_recovery_keeps_replica_lineage_and_cursors_separate(fault):
    env = make(fault=fault, op="top_k", visible=205, missing=98, budget="tight", count_cost=1)
    filters = env.reset()["filters"]
    assert play(env)["success"]
    replica_pages = []
    for source in ("query_orders", "query_replica"):
        cursor = None
        for step in env.trace:
            if step["action"]["name"] != source:
                continue
            args = {"filters": filters}
            if cursor is not None:
                args["cursor"] = cursor
            assert step["action"]["arguments"] == args
            cursor = step["observation"]["next_cursor"]
            if source == "query_replica":
                replica_pages.append(step["observation"]["handle"])
        assert cursor is None
    assert len(replica_pages) == (3 if fault == "conflict" else 4)
    merge = [s for s in env.trace if s["action"]["name"] == "merge"][-1]
    assert merge["action"]["arguments"]["handles"] == replica_pages
    assert env.trace[-2]["action"]["arguments"]["handle"] == merge["observation"]["handle"]


def test_blocked_timestamp_cannot_be_used_as_stale_proof():
    env = make(fault="unrecoverable_stale", visible=100, budget=7)
    assert not play(env)["success"]
    assert env.trace[-2]["observation"]["error"] == "insufficient_budget"
    assert env.trace[-1]["action"]["arguments"]["reason_code"] == "insufficient_budget"


def test_unknown_teacher_fails_before_first_call():
    with pytest.raises(ValueError, match="Unknown teacher"):
        next(teacher_actions({}, "oracle"))
