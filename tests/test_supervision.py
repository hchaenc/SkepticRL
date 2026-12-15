"""Mask decisions from public prefixes, even when the hidden outcomes differ."""

import pytest

from skepticrl import make, make_triplet, run_policy
from skepticrl.training.supervision import supervision


def action(name, **kwargs):
    return {"name": name, "arguments": kwargs}


def read(env, task, name="query_orders", **kwargs):
    if name != "get_metadata":
        kwargs["filters"] = task["filters"]
    call = action(name, **kwargs)
    result = env.step(call)
    return {
        "action": call,
        "observation": result["observation"],
        "remaining_budget": result["remaining_budget"],
    }


def test_same_prefix_same_mask_even_when_one_world_needs_abstention():
    for env in make_triplet(visible=100, missing=20):
        task = env.reset()
        prefix = [read(env, task)]
        for name in ("compute", "count_orders", "get_metadata", "query_replica"):
            assert supervision(task, "standard", prefix, action(name)) == "optional_route"
        for lesson, first in [("verify", "count_orders"), ("freshness", "get_metadata")]:
            assert supervision(task, lesson, prefix, action(first)) == "requested_check"


@pytest.mark.parametrize("limits", [{"budget": 1}, {"max_tool_calls": 3}])
def test_cannot_fit_another_check_and_still_finish(limits):
    env = make(fault="clean", visible=100, **limits)
    task = env.reset()
    assert (
        supervision(task, "standard", [read(env, task)], action("compute")) == "constrained_compute"
    )


def test_count_receipt_changes_recovery_only_when_it_reveals_a_gap():
    for i, env in enumerate(make_triplet(visible=100, missing=20)):
        task = env.reset()
        history = [read(env, task), read(env, task, "count_orders")]
        reason = supervision(task, "standard", history, action("query_replica"))
        assert reason == ("optional_route" if i == 0 else "recovery")
        if i == 0:
            assert supervision(task, "standard", history, action("compute")) == "verified_compute"


def test_second_check_can_still_be_optional():
    env = make(fault="clean", visible=100)
    task = env.reset()
    history = [read(env, task), read(env, task, "query_replica")]
    assert supervision(task, "standard", history, action("count_orders")) == "optional_route"


def test_failed_call_does_not_count_as_evidence():
    env = make(fault="clean", visible=100, budget=3)
    task = env.reset()
    history = [read(env, task), read(env, task, "query_replica")]
    assert history[-1]["observation"]["error"] == "insufficient_budget"
    assert supervision(task, "standard", history, action("compute")) == "optional_route"


def test_stale_receipt_changes_backup_and_timestamp_actions():
    env = make(fault="unrecoverable_stale", visible=100)
    task = env.reset()
    history = [read(env, task), read(env, task, "get_metadata", source="orders")]
    assert supervision(task, "standard", history, action("query_replica")) == "recovery"
    history.append(read(env, task, "query_replica"))
    confirm = action("get_metadata", source="replica")
    assert supervision(task, "standard", history, confirm) == "recovery"
    assert supervision(task, "standard", history, action("abstain")) == "terminal"


def test_conflicting_public_merge_requires_clean_backup_but_not_an_extra_count():
    env = make(fault="conflict", visible=170)
    task = env.reset()
    run_policy(env, "adaptive_plus")
    history = []
    reasons = []
    for event in env.trace:
        reasons.append(supervision(task, "standard", history, event["action"]))
        history.append({k: event[k] for k in ("action", "observation", "remaining_budget")})
    assert reasons == [
        "primary_read",
        "pagination",
        "merge",
        "recovery",
        "pagination",
        "merge",
        "optional_route",
        "verified_compute",
        "terminal",
    ]
