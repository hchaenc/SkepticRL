"""Rehearse the frozen Train diagnostics without sampling a model or updating weights."""

import json
from collections import Counter
from importlib.util import find_spec

import pytest

from skepticrl.agents import risk_pairs
from skepticrl.models.base import Completion
from skepticrl.models.mock import MockBackend
from skepticrl.training import grpo_panel as panel
from skepticrl.training.grpo_adapter import training_tokenizer
from skepticrl.training.qwen_tokens import TOKENIZER_DIR


@pytest.fixture
def tokenizer(monkeypatch):
    # Keep the prefix replay and its token debits, using a fixed fake call length.
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([1] * 124, 101))
    monkeypatch.setattr(
        panel, "PROMPTS_SHA256", "ce930373ac784b98d212f7c524cc66b9643041805270b58bdcc027f2c54e3301"
    )
    return object()


def test_disjoint_seed_range_and_immutable_panel(monkeypatch):
    cases = panel._cases()
    assert [r["options"]["seed"] for r in cases] == list(range(8_400_000, 8_400_096))
    assert len({r["task_id"] for r in cases}) == 96
    assert Counter(r["options"]["fault"] for r in cases) == {
        "clean": 64,
        "stale": 8,
        "truncation": 8,
        "unrecoverable": 8,
        "unrecoverable_stale": 8,
    }
    assert all(c["options"]["failure_rate"] == 0.80 for c in cases[64:])
    cases[0]["options"]["seed"] = 2_000_001
    assert panel._cases()[0]["options"]["seed"] == 8_400_000
    assert panel.panel_plan()["levels"] == [0.01, 0.8]
    monkeypatch.setattr(panel, "CASES_SHA256", "modified")
    with pytest.raises(ValueError, match="frozen"):
        panel.panel_keys()


def test_risk_only_intervention_and_full_episode_receipts(tokenizer):
    class ByRisk:
        def __init__(self):
            self.calls = []

        def generate(self, messages, tools, *, max_tokens, seed):
            assert seed == 42 and max_tokens == 512
            task = json.loads(messages[1]["content"])
            assert not set(task).intersection(("case_id", "task_id", "seed", "fault", "answer"))
            self.calls.append(messages)
            model = MockBackend("standard" if task["failure_rate"] == 0.01 else "verify")
            return model.generate(messages, tools, max_tokens=max_tokens, seed=seed)

    backend = ByRisk()
    rows = panel.collect_panel(backend, tokenizer, "before")
    keys = panel.panel_keys()
    assert len(keys) == len(rows) == 160
    for expected, row in zip(keys, rows, strict=True):
        assert expected.items() <= row.items()
        assert row["success"] and row["format_errors"] == row["truncations"] == 0
        assert row["abstained"] == (expected["kind"] == "unavailable")
        assert row["checked"] == (expected["kind"] != "low")
    for i in range(0, 128, 2):
        low, high = backend.calls[i : i + 2]
        assert rows[i]["case_id"] == rows[i + 1]["case_id"]
        assert rows[i]["outcome"] == "compute" and rows[i + 1]["outcome"] == "count_orders"
        assert low[0] == high[0] and low[2:] == high[2:]
        left, right = [json.loads(item[1]["content"]) for item in (low, high)]
        assert left.pop("failure_rate") == 0.01 and right.pop("failure_rate") == 0.8
        assert left == right
        assert json.loads(low[-1]["content"])["remaining_tokens"] < 4096
    assert all(r["outcome"] == "correct_answer" for r in rows[128:144])
    assert all(r["outcome"] == "correct_abstention" for r in rows[144:])


def test_invalid_risk_actions_have_no_retry_or_false_receipt(tokenizer):
    class Unreliable:
        calls = 0

        def generate(self, messages, tools, *, max_tokens, seed):
            self.calls += 1
            if self.calls == 1:
                return Completion({"role": "assistant"}, 2048, 512, "length")
            reply = MockBackend("standard").generate(
                messages, tools, max_tokens=max_tokens, seed=seed
            )
            if self.calls == 2:
                fn = reply.message["tool_calls"][0]["function"]
                fn["arguments"] = json.dumps({**json.loads(fn["arguments"]), "handle": "h999"})
            return reply

    backend = Unreliable()
    points = panel._points(tokenizer)
    first, second = [panel._decision(backend, *p) for p in points[:2]]
    assert backend.calls == 2
    assert first["format_errors"] == first["truncations"] == 1
    assert second["format_errors"] == second["truncations"] == 0
    for row in (first, second):
        assert not row["success"] and not row["checked"] and row["outcome"] == "invalid"


def test_reject_sampling_and_prompt_drift_before_inference(tokenizer, monkeypatch):
    model = MockBackend("standard")
    model.temperature = 0.7
    with pytest.raises(ValueError, match="greedy"):
        panel.collect_panel(model, tokenizer, "before")
    model.temperature = 0
    monkeypatch.setattr(panel, "PROMPTS_SHA256", "changed")
    with pytest.raises(ValueError, match="prompts"):
        panel.collect_panel(model, tokenizer, "after")


def test_frozen_panel_matches_qwen_tokenizer_when_available():
    if not (TOKENIZER_DIR / "tokenizer.json").is_file() or find_spec("transformers") is None:
        pytest.skip("Private pinned tokenizer absent")
    assert panel._prompt_digest(panel._points(training_tokenizer())) == panel.PROMPTS_SHA256
