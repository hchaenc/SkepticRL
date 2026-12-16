"""Offline checks of the compact, paired risk intervention."""

import json
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec

import pytest

from skepticrl.agents import compact_risk as cr
from skepticrl.agents import risk_pairs
from skepticrl.benchmark.store import _snapshot
from skepticrl.env import make
from skepticrl.evaluation.risk_response import paired_response
from skepticrl.models import hf_behavior
from skepticrl.models.base import Completion
from skepticrl.models.mock import MockBackend
from skepticrl.scenario import RISK_GRID
from skepticrl.training.dialogue import json_line
from skepticrl.training.qwen_tokens import EOS, TOKENIZER_DIR, load_tokenizer


def _case(name="private-id", **overrides):
    options = {"seed": 117, "fault": "clean", "visible": 201, "budget": "wide", **overrides}
    return {
        "task_id": name,
        "track": "deployment",
        "options": options,
        "snapshot_sha256": _snapshot(make(**options)),
    }


@pytest.fixture
def tokenizer(monkeypatch):
    def encode(*args):
        return [1] * 124, 101

    monkeypatch.setattr(risk_pairs, "_encode_turn", encode)
    return object()


class _Decision:
    def __init__(self, message, reason="tool_calls"):
        self.message = message
        self.reason = reason
        self.requests = []

    def generate(self, messages, tools, *, max_tokens, seed):
        assert seed == 42 and max_tokens == 512
        self.requests.append(messages)
        return Completion(self.message, 2500, 32, self.reason)


def _call(name, args):
    fn = {"name": name, "arguments": json.dumps(args)}
    call = {"id": "private-call", "type": "function", "function": fn}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def test_only_prior_varies_and_replay_validates_receipts(tokenizer, monkeypatch):
    case = _case()
    client = _Decision(_call("get_metadata", {"source": "orders"}))
    rows = [cr.risk_row(case, r, client, tokenizer=tokenizer) for r in cr.RISK_LEVELS]
    assert len(client.requests) == 3
    for messages, row, risk in zip(client.requests, rows, (0.01, 0.1, 0.8), strict=True):
        assert row["checked"] and row["outcome"] == "get_metadata"
        assert json.loads(messages[1]["content"])["failure_rate"] == risk
        assert messages[2:] == client.requests[0][2:]
        assert json.loads(messages[-1]["content"])["remaining_tokens"] == 4096 - 4 * 23
        assert "private-id" not in json.dumps(messages)
        assert cr.replay_risk(case, risk, json.loads(json.dumps(row)), tokenizer=tokenizer) == row
    assert len(client.requests) == 3
    fingerprint = sha256()
    for row, _ in cr._panel(json_line(case), tokenizer).values():
        fingerprint.update(json_line(vars(row)))
    monkeypatch.setattr(cr, "RISK_PROMPTS_SHA256", fingerprint.hexdigest())
    assert cr.verify_risk_prompts([case], tokenizer=tokenizer) == fingerprint.hexdigest()
    with pytest.raises(ValueError, match="frozen"):
        cr.verify_risk_prompts([_case("changed")], tokenizer=tokenizer)


def test_invalid_truncated_and_replica_metadata_stay_in_denominator(tokenizer):
    case = _case()
    clients = [
        _Decision(_call("get_metadata", {"source": "replica"})),
        _Decision(_call("get_metadata", {}), "length"),
        _Decision({"role": "assistant", "content": "no call"}, "stop"),
    ]
    rows = [
        cr.risk_row(case, risk, client, tokenizer=tokenizer)
        for risk, client in zip(cr.RISK_LEVELS, clients, strict=True)
    ]
    assert [r["outcome"] for r in rows] == ["other", "invalid", "invalid"]
    result = cr.risk_summary(rows)
    assert result["tasks"] == 1 and result["ci95"] == [0, 0]
    assert [r["rate"] for r in result["by_risk"]] == [0, 0, 0]
    assert all(len(c.requests) == 1 for c in clients)


def test_reject_bad_case_sampling_and_replay_tampering(tokenizer):
    case = _case()
    client = MockBackend("standard")
    row = cr.risk_row(case, 0.01, client, tokenizer=tokenizer)
    assert row["outcome"] == "compute"
    for bad in (_case(fault="truncation"), {**case, "track": "observable"}):
        with pytest.raises(ValueError, match="eligible"):
            cr.risk_row(bad, 0.01, client, tokenizer=tokenizer)
    with pytest.raises(ValueError, match="level"):
        cr.risk_row(case, 0.02, client, tokenizer=tokenizer)
    client.temperature = 0.7
    with pytest.raises(ValueError, match="greedy"):
        cr.risk_row(case, 0.01, client, tokenizer=tokenizer)
    for edit in [
        {"checked": True},
        {"failure_rate": 0.8},
        {"prompt_sha256": "replaced"},
        {"turn": {**row["turn"], "request_sha256": "changed"}},
        {"turn": {}},
    ]:
        with pytest.raises(ValueError):
            cr.replay_risk(case, 0.01, {**row, **edit}, tokenizer=tokenizer)
    with pytest.raises(ValueError):
        cr.replay_risk(case, 0.01, row, tokenizer=tokenizer, hf=True)


def test_paired_statistics_match_full_grid_without_publishing_rows():
    tasks = ["private-a", "private-b", "private-c"]
    responses = [
        (name, risk, risk >= (0.2, 0.7, 0.01)[idx] if idx != 1 else risk < 0.7)
        for idx, name in enumerate(tasks)
        for risk in RISK_GRID
    ]
    rows = [
        {
            "task_id": name,
            "failure_rate": risk,
            "checked": checked,
            "outcome": "count_orders" if checked else "compute",
        }
        for name, risk, checked in responses
        if risk in cr.RISK_LEVELS
    ]
    expected = paired_response(tasks, responses)
    summary = cr.risk_summary(rows)
    assert "private" not in json.dumps(summary)
    for key in ("tasks", "high_only", "low_only", "high_minus_low", "ci95"):
        assert summary[key] == expected[key]
    for bad in ([], rows[1:], [*rows, rows[0]], [*rows[:-1], {**rows[-1], "checked": 1}]):
        with pytest.raises(ValueError):
            cr.risk_summary(bad)


def test_offline_hf_replay_checks_generated_tokens_without_inference():
    if not (TOKENIZER_DIR / "tokenizer.json").is_file() or find_spec("transformers") is None:
        pytest.skip("Private pinned tokenizer absent")
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    case = _case()

    class Recorded:
        last_raw = None

        def generate(self, messages, tools, *, max_tokens, seed):
            prefix = hf_behavior.prompt_ids(tokenizer, messages, tools)
            text = '<tool_call>\n{"name": "get_metadata", "arguments": {}}\n</tool_call>'
            ids = tokenizer.encode(text, add_special_tokens=False) + [EOS]
            self.last_raw = {"text": text, "token_ids": ids}
            return hf_behavior.decode_completion(tokenizer, ids, len(prefix), max_tokens)

    row = cr.risk_row(case, 0.8, Recorded(), tokenizer=tokenizer)
    assert row["checked"] and cr.replay_risk(case, 0.8, row, tokenizer=tokenizer, hf=True) == row
    broken = deepcopy(row)
    broken["turn"]["raw"]["token_ids"][0] = 42
    with pytest.raises(ValueError):
        cr.replay_risk(case, 0.8, broken, tokenizer=tokenizer, hf=True)
