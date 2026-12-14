"""Public guidance and tool variants preserve the original action contracts."""

import json

import pytest

from skepticrl import make, make_triplet
from skepticrl.agents.prompts import GUIDANCE, PROMPTS, REVIEW, initial_messages, review_instruction
from skepticrl.agents.schemas import TOOLS, TOP_K_HINT, tools_for, validate_action
from skepticrl.benchmark.store import digest, encode


def test_original_prompt_and_tool_payloads_are_frozen():
    task = make(seed=7).reset()
    original = [initial_messages(task, p) for p in PROMPTS] + [REVIEW]
    assert digest(encode(original)) == (
        "7315fa5c6e6228e253ce5859562a38c2714056d650f3b4461757acfde2f28aac"
    )
    assert digest(encode(tools_for())) == (
        "d57050acef7b3b4d152a559758fea724ef005b90120b4ca6a08ed196c2e43392"
    )


@pytest.mark.parametrize("prompt", PROMPTS)
def test_guidance_changes_only_system_content_without_branch_leakage(prompt):
    group = make_triplet(seed=701, fault="stale", visible=131, missing=13)
    task = group[0].reset()
    baseline = initial_messages(task, prompt)
    for guidance in GUIDANCE:
        requests = [initial_messages(env.reset(), prompt, guidance=guidance) for env in group]
        assert requests[0] == requests[1] == requests[2]
        assert [msg["role"] for msg in requests[0]] == ["system", "user"]
        assert requests[0][1] == baseline[1]
        task_with_extras = dict(task, answer="PRIVATE", fault="PRIVATE")
        task_with_extras["filters"] = dict(task["filters"], other="PRIVATE")
        assert initial_messages(task_with_extras, prompt, guidance=guidance) == requests[0]
        if guidance != "baseline":
            system = requests[0][0]["content"]
            assert "Omit cursor" in system and "next_cursor=null" in system
            assert 'query_orders(filters=F, cursor="A")' in system
            assert 'query_replica(filters=F, cursor="B")' in system
            assert "merge(" in system


def test_pagination_ablation_preserves_strategy_instructions():
    task = make().reset()
    original = [initial_messages(task, p)[0]["content"] for p in PROMPTS]
    paging = [initial_messages(task, p, guidance="pagination")[0]["content"] for p in PROMPTS]
    assert paging[0].startswith(original[0])
    for before, after in zip(original, paging, strict=True):
        assert after == paging[0] + before.removeprefix(original[0])
    assert review_instruction("pagination") == review_instruction() == REVIEW


def test_enhanced_strategy_and_review_are_distinct():
    task = make().reset()
    standard, verify, double = [
        initial_messages(task, p, guidance="enhanced")[0]["content"] for p in PROMPTS
    ]
    assert "Always verify" not in standard and "draft" not in standard
    assert verify.startswith(standard) and "count_orders" in verify and "get_metadata" in verify
    assert double.startswith(standard) and "draft" in double
    assert "recompute" in review_instruction("enhanced")


def _contract(tools):
    return json.loads(
        json.dumps(tools),
        object_hook=lambda d: {key: value for key, value in d.items() if key != "description"},
    )


def test_tool_variants_use_the_same_contract_and_have_isolated_definitions():
    original = encode(TOOLS)
    updated = tools_for("clarified")
    assert updated != TOOLS
    assert _contract(updated) == _contract(TOOLS)
    functions = {tool["function"]["name"]: tool["function"] for tool in updated}
    assert TOP_K_HINT in functions["compute"]["description"]
    assert "next_cursor" in functions["query_orders"]["description"]
    assert "next_cursor" in functions["query_replica"]["description"]
    functions["compute"]["parameters"]["properties"].clear()
    assert encode(TOOLS) == original
    assert _contract(tools_for("clarified")) == _contract(TOOLS)
    assert tools_for("baseline") == TOOLS


@pytest.mark.parametrize("k", [5, "PRIVATE"])
def test_k_is_rejected_with_safe_feedback_only_for_clarified_top_k(k):
    args = {"op": "top_k", "handle": "h9", "k": k}
    action = {"name": "compute", "arguments": args}
    with pytest.raises(ValueError, match="do not match"):
        validate_action(action, "top_k")
    with pytest.raises(ValueError) as error:
        validate_action(action, "top_k", tool_version="clarified")
    assert str(error.value) == TOP_K_HINT
    assert "PRIVATE" not in str(error.value)
    assert args.pop("k") == k
    assert validate_action(action, "top_k", tool_version="clarified") is None
    args["extra"] = "PRIVATE"
    with pytest.raises(ValueError, match="do not match"):
        validate_action(action, "top_k", tool_version="clarified")


def test_unknown_versions_fail_closed():
    with pytest.raises(ValueError, match="guidance"):
        initial_messages(make().reset(), "verify", guidance="other")
    with pytest.raises(ValueError, match="guidance"):
        review_instruction("other")
    with pytest.raises(ValueError, match="tool version"):
        tools_for("other")
    with pytest.raises(ValueError, match="tool version"):
        validate_action({}, "sum", tool_version="other")
