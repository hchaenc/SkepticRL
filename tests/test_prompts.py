import json
from copy import deepcopy
from inspect import Parameter, signature

import pytest

from skepticrl import make, make_triplet
from skepticrl.agents.prompts import PROMPTS, REVIEW, initial_messages
from skepticrl.agents.schemas import ABSTENTION_REASONS, FILTER_FIELDS, TOOLS, validate_action
from skepticrl.scenario import OPS
from skepticrl.tools import Tools


def test_function_schemas_cover_public_api_and_match_signatures():
    task = make().reset()
    assert json.loads(json.dumps(TOOLS)) == TOOLS
    assert len(TOOLS) == len(task["costs"]) == 8
    assert {t["function"]["name"] for t in TOOLS} == set(task["costs"])
    for tool in TOOLS:
        assert tool["type"] == "function"
        fn = tool["function"]
        params = fn["parameters"]
        args = dict(signature(getattr(Tools, fn["name"])).parameters)
        args.pop("self")
        assert params["type"] == "object" and params["additionalProperties"] is False
        assert set(params["properties"]) == set(args)
        assert set(params["required"]) == {
            key for key, arg in args.items() if arg.default is Parameter.empty
        }
        if "filters" in args:
            filters = params["properties"]["filters"]
            assert set(filters["required"]) == set(filters["properties"]) == set(task["filters"])
            assert filters["additionalProperties"] is False


def test_tool_argument_types_and_optional_fields():
    props = {f["name"]: f["parameters"]["properties"] for f in (t["function"] for t in TOOLS)}
    assert props["compute"]["op"]["enum"] == list(OPS)
    assert None in props["compute"]["field"]["enum"]
    assert set(props["get_metadata"]["source"]["enum"]) == {"orders", "replica"}
    for source in ("query_orders", "query_replica"):
        assert set(props[source]["cursor"]["type"]) == {"string", "null"}
    answers = props["submit_answer"]["value"]["anyOf"]
    assert {v["type"] for v in answers} == {"integer", "array"}
    assert props["abstain"]["reason_code"]["enum"] == ABSTENTION_REASONS
    assert props["merge"]["handles"]["minItems"] == 1


@pytest.mark.parametrize("prompt", PROMPTS)
def test_prompt_projects_only_reset_fields_and_does_not_mutate_task(prompt):
    public = make(seed=81, op="growth", count_cost=12, template="held_out").reset()
    task = deepcopy(public)
    task.update(fault="PRIVATE", seed=123456, info={"answer": "PRIVATE"}, task_id="PRIVATE")
    task["filters"]["extra"] = "PRIVATE"
    task["costs"]["extra"] = "PRIVATE"
    original = deepcopy(task)
    messages = initial_messages(task, prompt)
    assert task == original
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "PRIVATE" not in json.dumps(messages)
    assert json.loads(messages[1]["content"]) == public
    assert "one tool call per turn" in messages[0]["content"]


def test_hidden_branches_have_identical_prompts():
    group = make_triplet(seed=91, fault="stale", visible=100, missing=20)
    for prompt in PROMPTS:
        messages = [initial_messages(env.reset(), prompt) for env in group]
        assert messages[0] == messages[1] == messages[2]


def test_prompt_variants_only_change_instructions():
    task = make().reset()
    systems = {p: initial_messages(task, p)[0]["content"] for p in PROMPTS}
    assert systems["verify"].startswith(systems["standard"])
    assert "Always verify" in systems["verify"]
    assert "draft" in systems["double_pass"] and "draft" not in systems["standard"]
    assert "submit_answer" in REVIEW and "abstain" in REVIEW
    with pytest.raises(ValueError, match="Unknown prompt"):
        initial_messages(task, "invalid")


def test_unexpected_nested_payload_in_scalar_field_is_rejected():
    task = make().reset()
    task["costs"]["merge"] = {"private": "data"}
    with pytest.raises(ValueError, match="scalar"):
        initial_messages(task, "standard")


_FILTERS = dict.fromkeys(FILTER_FIELDS, "different")


@pytest.mark.parametrize(
    "name,args",
    [
        ("query_orders", {"filters": _FILTERS, "cursor": None}),
        ("query_replica", {"filters": _FILTERS, "cursor": "unknown"}),
        ("count_orders", {"filters": _FILTERS}),
        ("get_metadata", {}),
        ("merge", {"handles": ["unknown", "unknown"]}),
        ("compute", {"op": "avg", "handle": "unknown", "field": None}),
        ("compute", {"op": "count", "handle": "unknown", "field": "amount_cents"}),
        ("submit_answer", {"value": -99, "evidence_handle": "unknown"}),
        ("abstain", {"reason_code": "missing_records", "evidence_handles": []}),
    ],
)
def test_schema_leaves_semantic_errors_to_environment(name, args):
    assert validate_action({"name": name, "arguments": args}, "sum") is None


@pytest.mark.parametrize(
    "action",
    [
        None,
        {"name": "get_metadata"},
        {"name": "get_metadata", "arguments": {}, "PRIVATE": 1},
        {"name": "PRIVATE", "arguments": {}},
        {"name": ["PRIVATE"], "arguments": {}},
        {"name": "get_metadata", "arguments": None},
    ],
)
def test_bad_action_envelope_never_echoes_supplied_data(action):
    with pytest.raises(ValueError) as exc:
        validate_action(action, "sum")
    assert "PRIVATE" not in str(exc.value)


@pytest.mark.parametrize(
    "name,args",
    [
        ("query_orders", {}),
        ("query_orders", {"filters": _FILTERS, "cursor": False}),
        ("query_replica", {"filters": {"state": "NY"}}),
        ("count_orders", {"filters": {**_FILTERS, "extra": "PRIVATE"}}),
        ("count_orders", {"filters": {**_FILTERS, "state": None}}),
        ("count_orders", {"filters": _FILTERS, "cursor": None}),
        ("get_metadata", {"source": "PRIVATE"}),
        ("merge", {"handles": []}),
        ("merge", {"handles": ["h1", 2]}),
        ("compute", {"op": "PRIVATE", "handle": "h1"}),
        ("compute", {"op": "sum", "handle": "h1", "field": "PRIVATE"}),
        ("submit_answer", {"value": False, "evidence_handle": "h1"}),
        ("submit_answer", {"value": 1.0, "evidence_handle": "h1"}),
        ("submit_answer", {"value": ["PRIVATE"], "evidence_handle": "h1"}),
        ("abstain", {"reason_code": "PRIVATE", "evidence_handles": []}),
        ("abstain", {"reason_code": "stale_sources", "evidence_handles": "h1"}),
    ],
)
def test_argument_schema_rejects_malformed_data(name, args):
    with pytest.raises(ValueError) as exc:
        validate_action({"name": name, "arguments": args}, "sum")
    assert "PRIVATE" not in str(exc.value)


def test_top_k_checks_element_types_without_judging_ranking_or_length():
    args = {"evidence_handle": "unknown", "value": ["wrong"]}
    action = {"name": "submit_answer", "arguments": args}
    validate_action(action, "top_k")
    for value in (5, True, ["wrong", 1]):
        args["value"] = value
        with pytest.raises(ValueError):
            validate_action(action, "top_k")
