"""Check the serialized training boundary independently of the teacher loop."""

import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from skepticrl import make, make_triplet
from skepticrl.agents.prompts import initial_messages
from skepticrl.agents.schemas import tools_for, validate_action
from skepticrl.benchmark.store import digest, encode
from skepticrl.cli import main
from skepticrl.training import pilot, plan_cases
from skepticrl.training.coverage import register_prefixes
from skepticrl.training.dialogue import demonstrate
from skepticrl.training.supervision import supervision

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("sft") / "private"
    pilot.build_pilot(out)
    return out


def test_pilot_reproduces_published_aggregates_and_preserves_mix(exported):
    report = (exported / "report.json").read_bytes()
    assert report == (ROOT / "docs/data/sft-pilot.json").read_bytes()
    stats = json.loads(report)
    assert stats["classes"] == {"clean": 40, "recoverable": 40, "unrecoverable": 40}
    assert stats["outcomes"] == {"correct_answer": 80, "correct_abstention": 40}
    assert stats["skills"]["missing_records"]["passed"] == 31
    assert stats["skills"]["stale_sources"]["passed"] == 9
    assert all(
        shape == {"1": 1, "2": 1, "3": 1}
        for shape in stats["stale_proofs_by_band_and_pages"].values()
    )
    assert all(s["status"] == "covered" for s in stats["skills"].values())
    assert stats["decisions"]["standard_clear"]["selective"]["n"] == 0
    assert stats["decisions"]["standard_clear"]["selective"]["risk_check_correlation"] is None
    manifest = json.loads((exported / "manifest.json").read_bytes())
    for name, sha in manifest.pop("files").items():
        assert digest((exported / name).read_bytes()) == sha
    assert manifest == stats["protocol"]
    assert manifest["enable_thinking"] is False
    assert json.loads((exported / "tools.json").read_bytes()) == tools_for("clarified")
    rows = list(map(json.loads, (exported / "candidates.jsonl").read_bytes().splitlines()))
    assert len(rows) == manifest["next_offset"] == len({r["task_id"] for r in rows})
    accepted = [r for r in rows if r["selected"]]
    assert len(accepted) == 120
    assert Counter((r["fault"], r["risk_band"]) for r in rows[:120]) == Counter(
        (r["fault"], r["risk_band"]) for r in accepted
    )
    assert all(r["is_correct"] and r["is_evidence_valid"] for r in accepted)
    assert all(r["execution_cost"] <= 2 * r["verify_cost"] for r in accepted)


def _check_exported_chat(example, row, case):
    assert set(example) == {"messages", "loss"}
    messages, loss = example["messages"], example["loss"]
    assert set(loss) == {"full", "selective"}
    assert len(messages) == len(loss["full"]) == len(loss["selective"])
    assert row["task_id"] == case.task_id and case.track == "sft"
    env = make(**case.options)
    task = env.reset()
    lesson = row["lesson"]
    prompt = "verify" if lesson == "verify" else "standard"
    expected = initial_messages(task, prompt, guidance="pagination")
    if lesson == "freshness":
        assert messages[0]["content"].startswith(expected[0]["content"] + "\n\nCheck primary")
        assert messages[1] == expected[1]
    else:
        assert messages[:2] == expected
    assert loss["full"][:2] == loss["selective"][:2] == [0, 0]
    history, ids = [], set()
    for i in range(2, len(messages), 2):
        message = messages[i]
        assert message["role"] == "assistant" and message["content"] == ""
        (call,) = message["tool_calls"]
        assert call["type"] == "function" and call["id"] not in ids
        ids.add(call["id"])
        action = call["function"]
        validate_action(action, task["op"], tool_version="clarified")
        reason = supervision(task, lesson, history, action)
        assert reason == row["reasons"][len(history)]
        assert loss["full"][i] == 1
        assert loss["selective"][i] == int(reason != "optional_route")
        result = env.step(action, schema_validated=True)
        assert result["done"] == (i == len(messages) - 1)
        if result["done"]:
            assert result["info"]["success"]
            assert result["reward"] == row["final_reward"]
            assert all(row[k] == v for k, v in result["info"].items())
            assert loss["selective"][i] == 1
            return len(ids)
        history.append(
            {
                "action": action,
                "observation": result["observation"],
                "remaining_budget": result["remaining_budget"],
            }
        )
        tool = messages[i + 1]
        assert tool["role"] == "tool" and tool["tool_call_id"] == call["id"]
        assert json.loads(tool["content"]) == {
            "observation": result["observation"],
            "remaining_budget": result["remaining_budget"],
            "remaining_calls": task["max_tool_calls"] - len(history),
            "remaining_tokens": task["max_generation_tokens"],
        }
        assert loss["full"][i + 1] == loss["selective"][i + 1] == 0
    pytest.fail("Chat ended without a terminal decision")


def test_replay_all_exported_examples_as_read_from_disk(exported):
    data = (exported / "sft.jsonl").read_bytes()
    for key in ("seed", "fault", "task_id", "teacher", "success", "reward", "info", "outcome"):
        assert f'"{key}"'.encode() not in data.replace(b'\\"', b'"')
    rows = list(map(json.loads, (exported / "candidates.jsonl").read_bytes().splitlines()))
    plan = plan_cases("sft", len(rows))
    active = [r for r in rows if r["selected"]]
    total = 0
    for i, (row, raw) in enumerate(zip(active, data.splitlines(keepends=True), strict=True)):
        assert i == row["example_index"] and digest(raw) == row["example_sha256"]
        total += _check_exported_chat(json.loads(raw), row, plan[row["index"]])
    assert total == json.loads((exported / "report.json").read_bytes())["supervision"]["full"]


def test_optional_decisions_use_only_the_public_prefix():
    seen = {}
    demos = [
        demonstrate(env, "standard")
        for env in make_triplet(failure_rate=0.01, visible=100, missing=20)
    ]
    for demo in demos:
        register_prefixes(seen, demo)
        assert demo.reasons[1] == "optional_route"
    assert len({encode(d.messages[:5]) for d in demos}) == 1
    altered = deepcopy(demos[0])
    altered.reasons[1] = "requested_check"
    with pytest.raises(ValueError, match="Conflicting"):
        register_prefixes(seen, altered)


def test_cli_check_refuses_changes_without_replacing_them(tmp_path, monkeypatch, capsys):
    out = tmp_path / "sample"
    monkeypatch.setattr(sys, "argv", ["skepticrl", "sft-pilot", "--out", str(out), "--check"])
    with pytest.raises(SystemExit):
        main()
    assert not out.exists()
    monkeypatch.setattr(
        pilot, "_collect", lambda: ({"sft.jsonl": b"ok"}, {"n": 1, "next_offset": 1})
    )
    pilot.build_pilot(out)
    main()
    assert "Verified 1 examples" in capsys.readouterr().out
    target = out / "sft.jsonl"
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        pilot.build_pilot(out)
    with pytest.raises(SystemExit):
        main()
    assert target.read_bytes() == b"changed"
