"""Exercise the chat loop against real episodes and offline completions."""

import json

import pytest

from skepticrl import make
from skepticrl.agents.loop import run_agent
from skepticrl.agents.prompts import REVIEW
from skepticrl.agents.schemas import TOOLS
from skepticrl.models.base import BackendError, Completion
from skepticrl.models.mock import MockBackend


def reply(name, arguments, *, finish="tool_calls", call_id="test"):
    call = {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }
    return Completion({"role": "assistant", "tool_calls": [call]}, 7, 2, finish)


class Script:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def generate(self, messages, tools, *, max_tokens, seed):
        assert tools == TOOLS
        self.requests.append((messages, max_tokens, seed))
        output = next(self.replies)
        if isinstance(output, Exception):
            raise output
        return output


@pytest.mark.parametrize("prompt", ["standard", "verify", "double_pass"])
def test_offline_multi_page_run(prompt):
    env = make(fault="clean", visible=200, op="top_k")
    result = run_agent(env, MockBackend(prompt), prompt, seed=1)
    assert result["final"]["info"]["success"]
    assert result["passes"] == (2 if prompt == "double_pass" else 1)
    assert len(result["turns"]) == len(env.trace)
    assert all(t["latency_ms"] >= 0 for t in result["turns"])
    assert result["first_attempt_valid"] and not result["format_recovered"]
    assert result["format_errors"] == result["format_retries"] == result["truncations"] == 0
    json.dumps(result, allow_nan=False)


def test_reset_tokens_and_budget_warning_are_shared_across_turns():
    env = make(fault="clean", visible=100, op="count", budget=1, max_generation_tokens=8)
    filters = env.reset()["filters"]
    env.step({"name": "get_metadata", "arguments": {}})  # Prior run must be discarded.
    backend = Script(
        reply("query_orders", {"filters": filters}, call_id="read"),
        reply("count_orders", {"filters": filters}, call_id="blocked"),
        reply("compute", {"op": "count", "handle": "h1"}),
        reply("submit_answer", {"value": 100, "evidence_handle": "h2"}),
    )
    result = run_agent(env, backend, "standard", seed=31, max_tokens=5)
    assert result["final"]["info"]["success"]
    assert result["prompt_tokens"] == 28 and result["completion_tokens"] == 8
    assert [cap for _, cap, _ in backend.requests] == [5, 5, 4, 2]
    assert all(seed == 31 for _, _, seed in backend.requests)
    messages = backend.requests[2][0]
    assert messages[-1]["role"] == "tool" and messages[-1]["tool_call_id"] == "blocked"
    assert json.loads(messages[-1]["content"]) == {
        "observation": {"error": "insufficient_budget", "required_cost": 2},
        "remaining_budget": 0,
        "remaining_calls": 18,
        "remaining_tokens": 4,
    }


@pytest.mark.parametrize(
    "draft",
    [
        reply("submit_answer", {"value": -5, "evidence_handle": "not_a_receipt"}),
        reply("abstain", {"reason_code": "missing_records", "evidence_handles": ["unknown"]}),
    ],
)
def test_held_draft_preserves_receipts_and_reveals_no_grade(draft):
    env = make(fault="clean", visible=100, op="count", budget=3, max_tool_calls=5)
    filters = env.reset()["filters"]
    backend = Script(
        reply("query_orders", {"filters": filters}),
        reply("compute", {"op": "count", "handle": "h1"}),
        draft,
        reply("count_orders", {"filters": filters}),
        reply("submit_answer", {"value": 100, "evidence_handle": "h2"}),
    )
    result = run_agent(env, backend, "double_pass", seed=41)
    assert result["final"]["info"]["success"]
    assert [t["pass"] for t in result["turns"]] == [1, 1, 1, 2, 2]
    assert result["turns"][2]["draft"]
    assert env.trace[2]["action"] == {
        "name": "review",
        "arguments": {"draft": result["turns"][2]["action"]},
    }
    assert sum(t["generated_tokens"] for t in env.trace) == result["completion_tokens"] == 10
    messages = backend.requests[3][0]
    assert messages[-2]["tool_calls"] == draft.message["tool_calls"]
    assert json.loads(messages[-1]["content"]) == {
        "observation": {"review": REVIEW},
        "remaining_budget": 2,
        "remaining_calls": 2,
        "remaining_tokens": 4090,
    }


@pytest.mark.parametrize("limit", [{"max_tool_calls": 1}, {"max_generation_tokens": 2}])
def test_review_cannot_reset_episode_limits(limit):
    env = make(**limit)
    backend = Script(reply("submit_answer", {"value": 1, "evidence_handle": "h0"}))
    result = run_agent(env, backend, "double_pass", seed=0)
    assert result["final"]["info"]["outcome"] == "budget_exhausted"
    assert result["passes"] == 1
    assert len(env.trace) == len(backend.requests) == 1


@pytest.mark.parametrize(
    "invalid",
    [
        Completion({"content": "submit 100"}, 7, 2, "stop"),
        Completion({"tool_calls": [{}, {}]}, 7, 2),
        Completion({"tool_calls": [float("nan")]}, 7, 2),
        reply("get_metadata", {}, finish="length"),
        reply("get_metadata", "{"),
        reply("get_metadata", "[]"),
        reply("get_metadata", '{"source":"orders","source":"replica"}'),
        reply("submit_answer", '{"value":NaN,"evidence_handle":"h1"}'),
        reply("submit_answer", {"value": True, "evidence_handle": "h1"}),
        reply("abstain", {"reason_code": "unknown", "evidence_handles": []}),
        reply("compute", {"op": "sum", "handle": 123}),
        reply("merge", {"handles": []}),
        reply("merge", {"handles": ["h1", 1]}),
        reply("query_orders", {"filters": {}}),
        reply("get_metadata", {"extra": "unknown"}),
        reply("nonexistent_tool", {}),
    ],
)
def test_zero_retries_preserves_strict_format_failure(invalid):
    env = make()
    result = run_agent(env, Script(invalid), "double_pass", seed=0, format_retries=0)
    assert result["final"]["info"]["outcome"] == "format_error"
    assert result["turns"][0]["format_error"] and not result["turns"][0]["draft"]
    assert result["format_errors"] == 1 and result["passes"] == 1
    assert result["format_retries"] == 0 and not result["first_attempt_valid"]
    assert not result["format_recovered"]
    json.dumps(result, allow_nan=False)


def test_two_retries_share_call_and_token_limits_without_spending_or_minting_handles():
    env = make(
        fault="clean", visible=100, op="count", budget=1, max_tool_calls=5, max_generation_tokens=10
    )
    filters = env.reset()["filters"]
    backend = Script(
        reply("get_metadata", {"source": "UNTRUSTED_TEXT"}, call_id="bad_enum"),
        reply("query_orders", {"filters": filters}, finish="length", call_id="cut_short"),
        reply("query_orders", {"filters": filters}),
        reply("compute", {"op": "count", "handle": "h1"}),
        reply("submit_answer", {"value": 100, "evidence_handle": "h2"}),
    )
    result = run_agent(env, backend, "standard", seed=0)
    assert result["final"]["info"]["success"] and result["final"]["remaining_budget"] == 0
    assert not result["first_attempt_valid"] and result["format_recovered"]
    assert result["format_errors"] == result["format_retries"] == 2
    assert result["truncations"] == 1
    assert (result["prompt_tokens"], result["completion_tokens"]) == (35, 10)
    assert [cap for _, cap, _ in backend.requests] == [10, 8, 6, 4, 2]
    assert len(env.trace) == 5
    for event in env.trace[:2]:
        assert event["remaining_budget"] == 1 and "handle" not in event["observation"]
    for attempt, (messages, _, _) in enumerate(backend.requests[1:3], start=1):
        assert messages[-1]["role"] == "user" and messages[-1]["content"]
        assert all(m["role"] not in ("assistant", "tool") for m in messages)
        assert "UNTRUSTED_TEXT" not in json.dumps(messages)
        feedback = json.loads(messages[-1]["content"])
        assert feedback["reason"] and feedback["instruction"]
        assert feedback["further_retries"] == 2 - attempt
        assert feedback["remaining_calls"] == 5 - attempt
        assert feedback["remaining_tokens"] == 10 - 2 * attempt
        assert feedback["remaining_budget"] == 1


def test_intermittent_errors_across_passes_can_recover_even_when_decision_is_wrong():
    env = make(fault="clean", visible=100, op="count")
    filters = env.reset()["filters"]
    wrong = reply("submit_answer", {"value": 101, "evidence_handle": "h2"})
    backend = Script(
        reply("query_orders", {"filters": filters}),
        reply("compute", "{"),
        reply("compute", {"op": "count", "handle": "h1"}),
        wrong,
        reply("nonexistent_tool", {}),
        wrong,
    )
    result = run_agent(env, backend, "double_pass", seed=1)
    assert result["final"]["info"]["outcome"] == "wrong_answer"
    assert result["first_attempt_valid"] and result["format_recovered"]
    assert result["format_errors"] == result["format_retries"] == 2
    assert result["truncations"] == 0
    assert [t["pass"] for t in result["turns"]] == [1, 1, 1, 1, 2, 2]
    assert [i for i, t in enumerate(result["turns"]) if t["format_error"]] == [1, 4]


@pytest.mark.parametrize("retries", [1, 2])
def test_retry_cap_is_shared_across_passes(retries):
    invalid = reply("submit_answer", {"value": True, "evidence_handle": "h1"})
    draft = reply("abstain", {"reason_code": "missing_records", "evidence_handles": []})
    backend = Script(invalid, draft, *([invalid] * retries))
    result = run_agent(make(), backend, "double_pass", seed=0, format_retries=retries)
    assert result["passes"] == 2 and result["turns"][1]["draft"]
    assert result["format_errors"] == retries + 1 and result["format_retries"] == retries
    assert not result["format_recovered"]
    assert result["final"]["info"]["outcome"] == "format_error"
    assert result["final"]["reward"] == -1


@pytest.mark.parametrize("limit", [{"max_tool_calls": 1}, {"max_generation_tokens": 2}])
def test_rejected_generation_at_hard_limit_cannot_trigger_extra_response(limit):
    backend = Script(reply("get_metadata", "{", finish="length"))
    result = run_agent(make(**limit), backend, "standard", seed=0)
    assert result["final"]["info"]["outcome"] == "budget_exhausted"
    assert result["format_errors"] == result["truncations"] == 1
    assert result["format_retries"] == 0 and not result["format_recovered"]
    assert len(backend.requests) == 1


def test_well_typed_but_semantically_invalid_actions_are_not_format_errors():
    env = make(fault="clean")
    filters = env.reset()["filters"]
    for action in (
        reply("compute", {"op": "sum", "handle": "unknown"}),
        reply("query_orders", {"filters": filters, "cursor": "unknown"}),
        reply("query_orders", {"filters": {**filters, "state": "unknown"}}),
        reply("abstain", {"reason_code": "missing_records", "evidence_handles": []}),
    ):
        result = run_agent(env, Script(action), "standard", seed=0)
        tool = action.message["tool_calls"][0]["function"]["name"]
        expected = "wrong_abstention" if tool == "abstain" else "invalid_action"
        assert result["final"]["info"]["outcome"] == expected
        assert result["first_attempt_valid"] and not result["format_recovered"]
        assert result["format_errors"] == result["format_retries"] == 0
        assert result["turns"][0]["format_error"] is None


@pytest.mark.parametrize("retries", [-1, 3, True])
def test_invalid_retry_config(retries):
    with pytest.raises(ValueError):
        run_agent(make(), Script(), "standard", seed=0, format_retries=retries)


@pytest.mark.parametrize("first", [reply("get_metadata", {}), reply("get_metadata", "{")])
def test_provider_failure_propagates_without_a_grade(first):
    env = make()
    backend = Script(first, BackendError("disconnected"))
    with pytest.raises(BackendError, match="disconnected"):
        run_agent(env, backend, "verify", seed=9)
    assert len(env.trace) == 1 and not env.trace[0]["done"]
