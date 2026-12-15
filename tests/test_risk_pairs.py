"""Paired risk prompts are public wire messages, never new benchmark cases or SFT data."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from skepticrl.agents import risk_pairs as rp
from skepticrl.agents.schemas import tools_for
from skepticrl.benchmark.store import _snapshot, digest, encode
from skepticrl.env import make
from skepticrl.scenario import RISK_GRID
from skepticrl.training.dialogue import json_line


def _record(name, **options):
    opts = {"seed": 117, "fault": "clean", "visible": 201, **options}
    return {
        "task_id": name,
        "track": "deployment",
        "options": opts,
        "snapshot_sha256": _snapshot(make(**opts)),
    }


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    records = [
        _record("private-multi"),
        _record("private-single", visible=100),
        _record("private-fault", fault="truncation"),
        _record("private-optional", budget=5),
        _record("private-constrained", budget=4),
        {"track": "paired"},
    ]

    def load(root, split):
        assert root == tmp_path and split == "dev"
        return {"sha256": "a" * 64}, [{"track": "pilot"}, *records]

    def debit(tokenizer, tools, history, message):
        assert tokenizer == "pinned" and tools == tools_for("clarified")
        assert isinstance(message["tool_calls"][0]["function"]["arguments"], dict)
        # Deliberately vary generated length, independently of the 777 prompt tokens.
        return [1] * (777 + len(history)), 777

    monkeypatch.setattr(rp, "load_split", load)
    monkeypatch.setattr(rp, "remaining_cases", lambda rows: rows[1:])
    monkeypatch.setattr(rp, "load_tokenizer", lambda path: "pinned")
    monkeypatch.setattr(rp, "_encode_turn", debit)
    return tmp_path


def test_only_published_risk_varies_within_each_task(cohort):
    rows = list(rp.iter_risk_pairs(cohort))
    assert len(rows) == 20
    for batch, names in (
        (rows[:10], ["query_orders"] * 3 + ["merge"]),
        (rows[10:], ["query_orders"]),
    ):
        assert tuple(r.failure_rate for r in batch) == RISK_GRID
        assert len({r.task_id for r in batch}) == 1
        for row in batch:
            messages = deepcopy(row.messages)
            public = json.loads(messages[1]["content"])
            assert public["failure_rate"] == row.failure_rate
            assert not ({"task_id", "seed", "fault", "snapshot_sha256"} & public.keys())
            public["failure_rate"] = RISK_GRID[0]
            messages[1]["content"] = json.dumps(public)
            assert json_line(messages) == json_line(batch[0].messages)
            assert row.tools == tools_for("clarified")
        messages = batch[0].messages
        actions = [m["tool_calls"][0]["function"] for m in messages[2::2]]
        assert [a["name"] for a in actions] == names
        assert all(isinstance(a["arguments"], str) for a in actions)
        assert messages[-1]["role"] == "tool"
        budgets = [json.loads(m["content"])["remaining_tokens"] for m in messages[3::2]]
        assert budgets == [4094, 4090, 4084, 4076][: len(names)]
    # A caller cannot alter subsequent prompts via shared nested objects.
    rows[0].messages[-1].clear()
    rows[0].tools[0].clear()
    assert rows[1].messages[-1] and rows[1].tools[0]


def test_public_aggregate_replays_positive_control_and_pins_requests(cohort):
    report = rp.risk_plan(cohort)
    assert report == rp.risk_plan(cohort)
    assert report["remaining_deployment_tasks"] == 5
    assert report["eligible_tasks"] == 2 and report["prompts_per_model"] == 20
    assert report["excluded"] == {
        "not_clean": 1,
        "insufficient_budget_or_calls": 1,
        "no_full_replica": 1,
        "visible_anomaly": 0,
    }
    assert report["adaptive_plus"][0]["checked"] < report["adaptive_plus"][-1]["checked"] == 2
    assert report["adaptive_response"]["tasks"] == 2
    assert report["adaptive_response"]["high_minus_low"] > 0
    assert report["format_retries"] == report["temperature"] == 0
    assert report["enable_thinking"] is False
    expected = b"".join(json_line(vars(r)) for r in rp.iter_risk_pairs(cohort))
    assert report["prompts_sha256"] == sha256(expected).hexdigest()
    assert b"private-" not in encode(report)
    assert report.pop("protocol_sha256") == digest(encode(report))


def test_rejects_counterfactual_with_price_drift(cohort, monkeypatch):
    original = rp.initial_messages

    def leaky(task, *args, **kwargs):
        if task["failure_rate"] == 0.8:
            task["costs"]["count_orders"] += 1
        return original(task, *args, **kwargs)

    monkeypatch.setattr(rp, "initial_messages", leaky)
    with pytest.raises(ValueError, match="another prompt field"):
        rp.risk_plan(cohort)


@pytest.mark.parametrize("change", [{"conflicts": 1}, {"distinct_ids": 99}, {"next_cursor": "c"}])
def test_filter_visible_anomalies_before_pairing(cohort, change):
    messages = list(rp.iter_risk_pairs(cohort))[-1].messages
    last = json.loads(messages[-1]["content"])
    last["observation"].update(change)
    messages[-1]["content"] = json.dumps(last)
    assert rp._exclude(messages) == "visible_anomaly"


def test_control_cannot_count_an_attempt_without_receipt(cohort, monkeypatch):
    step = rp.OrdersEnv.step

    def blocked(self, action, **kwargs):
        if action["name"] in ("count_orders", "query_replica"):
            return {"done": False, "observation": {"error": "insufficient_budget"}}
        return step(self, action, **kwargs)

    monkeypatch.setattr(rp.OrdersEnv, "step", blocked)
    with pytest.raises(ValueError, match="valid receipt"):
        rp.risk_plan(cohort)
