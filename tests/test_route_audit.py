"""Exercise the Train-only diagnostics without relying on the private 2,000 chats."""

import json
from types import SimpleNamespace

import pytest

from skepticrl.benchmark.store import digest
from skepticrl.env import make
from skepticrl.training import route_audit as audit
from skepticrl.training.coverage import inspect_demo, risk_band
from skepticrl.training.dialogue import demonstrate, json_line


def _demo(i=0, lesson="standard", risk=0.01, fault="clean"):
    env = make(seed=8_200_000 + i, visible=100, fault=fault, failure_rate=risk, budget="wide")
    demo = demonstrate(env, lesson)
    row = {
        "lesson": lesson,
        "stream": "standard_calibrated" if lesson == "standard" else lesson,
        "risk": risk,
        "risk_band": risk_band(risk),
        **inspect_demo(env.reset(), demo, fault),
    }
    chat = demo.example(include_weighted=True)
    turns = [
        {"loss": {arm: values[k] for arm, values in chat["loss"].items()}}
        for k in range(2, len(chat["messages"]), 2)
    ]
    return row, chat, turns


def test_train_only_and_per_epoch(tmp_path, monkeypatch):
    items = [
        _demo(),
        _demo(1, risk=0.8),
        _demo(2, lesson="verify", risk=0.8),
        _demo(3, lesson="freshness"),
        _demo(4, fault="conflict"),
        _demo(5, lesson="verify"),  # Accepted but held out.
    ]
    examples = [json_line(chat) for _, chat, _ in items]
    candidates = [json_line({"selected": False})]
    for i, (row, _, _) in enumerate(items):
        row.update(selected=True, example_index=i, example_sha256=digest(examples[i]))
        candidates.append(json_line(row))
    (tmp_path / "candidates.jsonl").write_bytes(b"".join(candidates))
    (tmp_path / "sft.jsonl").write_bytes(b"".join(examples))

    expected = {"dialogues": 5, "full_turns": 25, "selective_turns": 21}
    plan = SimpleNamespace(
        groups=[{"epoch": e, "indices": [3, 0, 4, 2, 1]} for e in (1, 2)],
        read=lambda i: items[i][2],
        report={"partition": {"train": expected}},
    )
    monkeypatch.setattr(audit, "CORPUS", tmp_path)
    monkeypatch.setattr(audit, "_source", lambda _: None)
    monkeypatch.setattr(audit, "load_plan", lambda *args: plan)

    result = audit.route_audit()
    assert result["reasons"]["constrained_compute"] == {"n": 0, "tools": {"compute": 0}}
    assert result["reasons"]["optional_route"]["n"] == 4
    assert result["optional_followups"] == {"count_orders": 2}
    assert result["first_decision"]["standard"] == {
        "n": 3,
        "masked": {"compute": 1, "query_replica": 1},
        "supervised": {"query_replica": 1},
    }
    assert result["first_decision"]["verify"]["supervised"] == {"count_orders": 1}
    assert result["first_decision"]["freshness"]["supervised"] == {"get_metadata": 1}
    optional = result["risk"]["standard_discretionary"]
    assert (
        optional["1%"] == optional["1-5%"] == {"n": 1, "checks": 0, "first_actions": {"compute": 1}}
    )
    assert optional["80%"]["checks"] == optional["30-80%"]["n"] == 1
    assert optional["7.5-20%"]["n"] == 0
    assert result["risk"]["standard_calibrated_all"]["1%"]["checks"] == 1
    for private in ("example_sha256", "example_index", "messages", "task_id"):
        assert private not in json.dumps(result)

    expected["dialogues"] += 1
    with pytest.raises(ValueError, match="totals"):
        audit.route_audit()
    (tmp_path / "sft.jsonl").write_bytes(b" " + b"".join(examples))
    with pytest.raises(ValueError, match="candidate"):
        audit.route_audit()


@pytest.mark.parametrize(
    "field", ["risk", "reasons", "route", "flag", "message_mask", "token_mask"]
)
def test_reject_drift(field):
    row, example, turns = _demo()
    if field == "risk":
        row["risk"] = 0.8
    if field == "reasons":
        row["reasons"][1] = "constrained_compute"
    if field == "route":
        row["route"] = "query_replica"
    if field == "flag":
        row["route_supervised"] = True
    if field == "message_mask":
        example["loss"]["selective"][4] = 1
    if field == "token_mask":
        turns[1]["loss"]["weighted"] = 1
    with pytest.raises(ValueError):
        audit._checked_calls(row, example, turns)


def test_frozen_train_if_present():
    if not all(p.is_dir() for p in (audit.CORPUS, audit.DEFAULT_OUT, audit.TOKENS)):
        pytest.skip("Private SFT exports absent")
    report = audit.route_audit()
    assert (report["dialogues"], report["full_turns"], report["selective_turns"]) == (
        1900,
        12677,
        11301,
    )
    assert report["reasons"]["constrained_compute"]["n"] == 0
    assert report["reasons"]["verified_compute"]["n"] == 1106
    assert report["reasons"]["requested_check"]["tools"] == {
        "get_metadata": 545,
        "count_orders": 474,
    }
    assert report["reasons"]["recovery"]["n"] == 685
    assert report["first_decision"]["standard"]["masked"] == {
        "compute": 458,
        "count_orders": 747,
        "query_replica": 86,
    }
    assert report["optional_followups"] == {"count_orders": 85}
    for cohort, band, checks, n in [
        ("standard_calibrated_all", "1-5%", 75, 412),
        ("standard_discretionary", "1%", 4, 111),
        ("standard_discretionary", "80%", 104, 105),
    ]:
        group = report["risk"][cohort][band]
        assert (group["checks"], group["n"]) == (checks, n)
