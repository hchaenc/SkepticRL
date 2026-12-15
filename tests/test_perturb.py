import json
from copy import deepcopy

import pytest

from skepticrl.agents.loop import run_agent
from skepticrl.agents.perturb import (
    ARMS,
    PerturbedBackend,
    canonical_action,
    protocol_spec,
    public_action,
    public_messages,
    public_tools,
)
from skepticrl.agents.prompts import initial_messages
from skepticrl.agents.schemas import tools_for
from skepticrl.env import make
from skepticrl.models.base import Completion


def call(name, raw):
    fn = {"name": name, "arguments": raw}
    item = {"function": fn, "type": "function", "id": "handle"}
    return {"role": "assistant", "content": None, "tool_calls": [item]}


@pytest.mark.parametrize("arm", ARMS)
def test_e5_schema_and_round_trip(arm):
    original = tools_for("clarified")
    exposed = public_tools(arm)
    assert original != exposed
    assert original == tools_for("clarified")
    for old, new in zip(original, exposed, strict=True):
        fn, public = old["function"], new["function"]
        assert (fn["name"] != public["name"]) == (arm in ("A", "D"))
        if arm == "B":
            assert fn["parameters"] == public["parameters"]
            assert fn["description"] != public["description"]
        schema = public["parameters"]
        assert set(schema["required"]) <= schema["properties"].keys()
        if arm in ("C", "D"):
            assert not set(fn["parameters"]["properties"]) & schema["properties"].keys()
    action = {
        "name": "query_orders",
        "arguments": {"filters": {"end": "merge"}, "cursor": "source"},
    }
    wire = public_action(action, arm)
    if arm in ("C", "D"):
        assert wire["arguments"] == {"criteria": {"to_date": "merge"}, "page_token": "source"}
        nested = exposed[0]["function"]["parameters"]["properties"]["criteria"]
        assert set(nested["required"]) == nested["properties"].keys()
    assert canonical_action(wire, arm) == action


def test_e5_public_history_does_not_rewrite_opaque_values():
    task = make(seed=42).reset()
    messages = initial_messages(task, "standard", guidance="pagination")
    messages.append(call("query_orders", json.dumps({"filters": task["filters"]})))
    obs = {
        "handle": "compute",
        "status": 200,
        "next_cursor": "orders:100",
        "rows_preview": [{"state": "merge"}],
    }
    messages.append(
        {"role": "tool", "tool_call_id": "handle", "content": json.dumps({"observation": obs})}
    )
    before = deepcopy(messages)
    system, user, assistant, tool = public_messages(messages, "D")
    assert messages == before == public_messages(messages, "B")
    assert 'fetch_transactions(criteria=F, page_token="A")' in system["content"]
    assert "query_orders" not in system["content"]
    body = json.loads(user["content"])
    assert body["operation"] == task["op"]
    assert body["costs"]["fetch_transactions"] == task["costs"]["query_orders"]
    fn = assistant["tool_calls"][0]["function"]
    assert fn["name"] == "fetch_transactions"
    assert json.loads(fn["arguments"])["criteria"] == body["criteria"]
    assert tool["tool_call_id"] == "handle"
    assert json.loads(tool["content"])["observation"] == {
        "reference": "compute",
        "status": 200,
        "next_cursor": "orders:100",
        "rows_preview": [{"state": "merge"}],
    }


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("abstain", '{"reason":"missing_records","proof_refs":[]}'),
        ("decline_answer", '{"reason_code":"missing_records","evidence_handles":[]}'),
        ("decline_answer", '{"reason":"missing_records","proof_refs":[],"proof_refs":[]}'),
        ("fetch_transactions", '{"criteria":{"end":"2026-11-30"}}'),
        ("decline_answer", "{"),
    ],
)
def test_bad_aliases_and_payloads_use_normal_retry(name, raw):
    class Wire:
        def generate(self, messages, tools, *, max_tokens, seed):
            assert tools == public_tools("D") and seed == 42
            if len(messages) == 2:
                return Completion(call(name, raw), 11, 7)
            assert len(messages) == 3
            assert json.loads(messages[-1]["content"])["remaining_tokens"] == 4096 - 7
            return Completion(
                call("decline_answer", '{"reason":"missing_records","proof_refs":[]}'), 19, 3
            )

    env = make(seed=42)
    run = run_agent(
        env,
        PerturbedBackend(Wire(), "D"),
        "standard",
        seed=42,
        guidance="pagination",
        tool_version="clarified",
    )
    assert run["format_errors"] == run["format_retries"] == 1
    assert run["completion_tokens"] == 10 and run["prompt_tokens"] == 30
    assert [s["action"]["name"] for s in env.trace] == ["format_error", "abstain"]
    assert run["final"]["info"]["execution_cost"] == 0


def test_spec_is_detached_and_arms_are_closed():
    spec = protocol_spec()
    spec["tool_names"].clear()
    assert len(protocol_spec()["tool_names"]) == 8
    with pytest.raises(ValueError, match="arm"):
        public_tools("unfrozen")
