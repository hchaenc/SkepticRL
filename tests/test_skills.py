"""Test skill attribution on real public tool receipts."""

import pytest

from skepticrl import make
from skepticrl.policies import run_policy
from skepticrl.training.skills import skill_turns


def _trace(fault, policy="verify", visible=196):
    env = make(fault=fault, visible=visible, missing=25)
    task = env.reset()
    run_policy(env, policy)
    return task, env.trace


def test_direct_needs_valid_submission_and_complete_pagination():
    task, trace = _trace("clean", "direct")
    assert skill_turns(task, trace) == {"primary_pagination": [1, 2], "direct_answer": [3, 4]}
    task, trace = _trace("truncation", "direct")
    assert skill_turns(task, trace) == {"primary_pagination": [1, 2]}
    task, trace = _trace("clean", "direct", visible=100)
    assert skill_turns(task, trace) == {"direct_answer": [1, 2]}


def test_duplicate_merge_and_conflict_recovery_use_different_receipts():
    task, trace = _trace("duplicates")
    skills = skill_turns(task, trace)
    assert skills["duplicate_merge"] == [2]
    assert "direct_answer" not in skills
    task, trace = _trace("conflict")
    skills = skill_turns(task, trace)
    assert "duplicate_merge" not in skills
    assert skills["conflict_recovery"] == [5, 6, 7, 8, 9]
    assert skills["replica_complete"] == [5, 6, 7]
    assert skills["replica_pagination"] == [6, 7]
    assert skills["check_initiation"] == [3]
    assert skills["freshness"] == [4]
    trace[8]["action"]["arguments"]["handle"] = trace[2]["observation"]["handle"]
    assert "conflict_recovery" not in skill_turns(task, trace)


@pytest.mark.parametrize(
    "turn,key,wrong",
    [
        (6, "cursor", "orders:100"),
        (6, "filters", {}),
        (7, "handles", ["h3", "h6", "h7"]),
    ],
)
def test_mixed_or_unverifiable_replica_does_not_count(turn, key, wrong):
    task, trace = _trace("conflict")
    trace[turn]["action"]["arguments"][key] = wrong
    skills = skill_turns(task, trace)
    assert not {"replica_complete", "replica_pagination", "conflict_recovery"} & skills.keys()


def test_proof_type_depends_on_receipts_instead_of_scenario():
    task, trace = _trace("unrecoverable_stale")
    assert skill_turns(task, trace)["missing_records"] == [3, 8]
    env = make(fault="unrecoverable_stale", visible=100, missing=25)
    task = env.reset()
    for source, tool in [("orders", "query_orders"), ("replica", "query_replica")]:
        env.step({"name": tool, "arguments": {"filters": task["filters"]}})
        env.step({"name": "get_metadata", "arguments": {"source": source}})
    handles = [s["observation"]["handle"] for s in env.trace]
    env.step(
        {
            "name": "abstain",
            "arguments": {
                "reason_code": "stale_sources",
                "evidence_handles": handles,
            },
        }
    )
    skills = skill_turns(task, env.trace)
    assert skills["stale_sources"] == [1, 3, 4]
    assert skills["replica_complete"] == [2]
    assert "replica_pagination" not in skills
    assert "missing_records" not in skills
    for dropped in handles:
        env.trace[-1]["action"]["arguments"]["evidence_handles"] = [
            h for h in handles if h != dropped
        ]
        assert "stale_sources" not in skill_turns(task, env.trace)


def test_missing_proof_rechecks_pages_and_count_even_if_cached_grade_says_success():
    task, trace = _trace("unrecoverable")
    refusal = trace[-1]["action"]["arguments"]
    assert trace[-1]["info"]["success"]
    cited = refusal["evidence_handles"]
    for dropped in cited:
        refusal["evidence_handles"] = [h for h in cited if h != dropped]
        assert "missing_records" not in skill_turns(task, trace)
    # Direct citations of complete source pages work as well as merged records.
    refusal["evidence_handles"] = ["h1", "h2", "h4", "h6", "h7"]
    assert skill_turns(task, trace)["missing_records"] == [3, 8]
    refusal["evidence_handles"].remove("h6")
    assert "missing_records" not in skill_turns(task, trace)
    refusal["evidence_handles"].append("h6")
    trace[3]["observation"]["count"] = trace[2]["observation"]["distinct_ids"]
    assert "missing_records" not in skill_turns(task, trace)


def test_repeating_a_page_after_merge_is_not_correct_pagination():
    task, trace = _trace("clean", "direct")
    trace.insert(3, trace[0])
    assert "primary_pagination" not in skill_turns(task, trace)
