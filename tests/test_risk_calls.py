"""Offline codec checks for forced tool names and the first unforced call."""

import json
from copy import deepcopy
from importlib.util import find_spec

import pytest

from skepticrl.agents import risk_calls as rc
from skepticrl.agents.risk_pairs import RiskPrompt, _prefix
from skepticrl.agents.schemas import tools_for
from skepticrl.env import make
from skepticrl.models.base import Completion
from skepticrl.training.qwen_tokens import TOKENIZER_DIR, load_tokenizer


def _reply(name, args, reason="tool_calls"):
    fn = {"name": name, "arguments": json.dumps(args)}
    call = {"type": "function", "id": "private-id", "function": fn}
    return Completion(
        {"role": "assistant", "content": "private-text", "tool_calls": [call]}, 2600, 24, reason
    )


def _state():
    env = make(seed=93, visible=201, fault="clean", budget="wide", op="sum")
    filters = env.reset()["filters"]
    env.step({"name": "query_orders", "arguments": {"filters": filters}}, generated_tokens=54)
    return env, filters


def test_count_page_timestamp_and_compute_require_valid_execution():
    env, filters = _state()
    trace = deepcopy(env.trace)
    for tool, args, expected in [
        ("count_orders", {"filters": filters}, "count_orders"),
        ("query_replica", {"filters": filters}, "query_replica"),
        ("query_replica", {"filters": filters, "cursor": "orders:100"}, "invalid"),
        ("count_orders", {"filters": {**filters, "end": "1900-01-01"}}, "invalid"),
        ("get_metadata", {}, "get_metadata"),
        ("get_metadata", {"source": "orders"}, "get_metadata"),
        ("get_metadata", {"source": "replica"}, "other"),
        ("compute", {"op": "sum", "handle": "h1"}, "compute"),
        ("compute", {"op": "sum", "handle": "missing"}, "invalid"),
        ("query_orders", {"filters": filters}, "other"),
    ]:
        record = rc.greedy_record(_reply(tool, args), "sum")
        assert "private-" not in json.dumps(record)
        assert rc.greedy_outcome(json.loads(json.dumps(record)), env) == expected
        assert env.trace == trace


def test_truncated_duplicate_malformed_and_empty_calls_count_zero():
    env, _ = _state()
    duplicate = _reply("get_metadata", {})
    duplicate.message["tool_calls"][0]["function"]["arguments"] = (
        '{"source":"orders","source":"orders"}'
    )
    for reply in [
        duplicate,
        _reply("submit_answer", {"value": ["x"], "evidence_handle": "h1"}),
        _reply("get_metadata", {}, "length"),
        _reply("get_metadata", {"unknown": "private-arg"}),
        Completion({"role": "assistant", "content": "private-text"}, 40, 0, "stop"),
    ]:
        record = rc.greedy_record(reply, "sum")
        assert "private-" not in json.dumps(record)
        assert record["action"] is None
        assert rc.greedy_outcome(record, env) == "invalid"


def test_bad_usage_or_record_cannot_become_a_greedy_receipt():
    env, _ = _state()
    record = rc.greedy_record(_reply("get_metadata", {}), "sum")
    for edit in ({"completion_tokens": True}, {"completion_tokens": 0}, {"arbitrary": 1}):
        with pytest.raises(ValueError):
            rc.greedy_outcome({**record, **edit}, env)


class _Tokenizer:
    def apply_chat_template(self, history, **kwargs):
        assert kwargs == {
            "tools": tools_for("clarified"),
            "tokenize": False,
            "enable_thinking": False,
            "add_generation_prompt": True,
        }
        assert isinstance(history[2]["tool_calls"][0]["function"]["arguments"], dict)
        return json.dumps(history) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord, text))


def test_common_prefix_and_name_boundaries(monkeypatch):
    tok = _Tokenizer()
    messages = [
        {},
        {},
        _reply("query_orders", {"filters": {}}).message,
        {"content": '{"remaining_tokens":2000}'},
    ]
    row = RiskPrompt("private", 0.01, messages, tools_for("clarified"))
    before = deepcopy(messages)
    prefix = rc.chat_ids(row, tok)
    probes = rc.probes(row, tok)
    monkeypatch.setattr(tok, "apply_chat_template", lambda *a, **k: pytest.fail("rendered twice"))
    assert probes == rc.probes(row, tok, prefix=prefix)
    assert messages == before
    for name, probe in probes.items():
        start = probe["positions"][0]
        assert probe["token_ids"][:start] == prefix + list(map(ord, '<tool_call>\n{"name": "'))
        assert [probe["token_ids"][i] for i in probe["positions"]] == list(map(ord, name))
    row.messages[-1]["content"] = '{"remaining_tokens":2}'
    with pytest.raises(ValueError, match="allowance"):
        rc.probes(row, tok, prefix=prefix)


def test_pinned_qwen_tokens_match_real_pagination_history():
    if not (TOKENIZER_DIR / "tokenizer.json").is_file() or find_spec("transformers") is None:
        pytest.skip("Private pinned tokenizer absent")
    tok = load_tokenizer(TOKENIZER_DIR)
    env = make(seed=100, fault="clean", visible=201, budget="wide")
    messages = _prefix(env, env.reset(), tok)
    row = RiskPrompt(
        "private",
        json.loads(messages[1]["content"])["failure_rate"],
        messages,
        tools_for("clarified"),
    )
    probes = rc.probes(row, tok)
    expected = {
        "compute": [27706],
        "count_orders": [1830, 37129],
        "query_replica": [1631, 25533, 15317],
        "get_metadata": [455, 22220],
    }
    assert {
        tool: [p["token_ids"][i] for i in p["positions"]] for tool, p in probes.items()
    } == expected
    assert len(rc.chat_ids(row, tok)) == 2960
