"""Synthetic SFT records exercise the first-choice diagnostic without private artifacts."""

import json
from types import SimpleNamespace

import pytest

from skepticrl.agents import risk_pairs
from skepticrl.benchmark.store import _snapshot, digest
from skepticrl.env import make
from skepticrl.training import decision_sft as sft
from skepticrl.training.dialogue import json_line
from skepticrl.training.screening import screen


@pytest.fixture
def sample(tmp_path, monkeypatch):
    # Independent mixed-stream indices. Reuse the real masks, primary scan and teacher.
    rows, chats, tokens = [], [], []
    for i, index in enumerate([12019, 12025, 12003, 12002]):
        stream = "standard_balanced"
        case = sft.mix_case(stream, index)
        record = {**vars(case), "snapshot_sha256": _snapshot(make(**case.options))}
        row, demonstration = screen(index, record, "standard")
        example = demonstration.example(include_weighted=True)
        chat = json_line(example)
        row.update(stream=stream, selected=True, example_index=i, example_sha256=digest(chat))
        rows.append(json_line(row))
        chats.append(chat)
        tokens.append(
            [
                {
                    "loss": {arm: weights[j] for arm, weights in example["loss"].items()},
                    "input_ids": [91, 92, 93],
                    "prompt_length": 2,
                }
                for j in range(2, len(example["messages"]), 2)
            ]
        )
    (tmp_path / "candidates.jsonl").write_bytes(b"".join(rows))
    (tmp_path / "sft.jsonl").write_bytes(b"".join(chats))
    plan = SimpleNamespace(
        groups=[{"epoch": n, "indices": [0, 1, 2]} for n in (1, 2)],
        validation=[3],
        read=tokens.__getitem__,
    )
    monkeypatch.setattr(sft, "load_plan", lambda *args: plan)
    monkeypatch.setattr(sft, "CORPUS", tmp_path)
    monkeypatch.setattr(sft, "_source", lambda root: None)
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([8] * 12, 10))
    monkeypatch.setattr(sft, "chat_ids", lambda *args: [91, 92])
    return plan


def test_exact_prefix_population_and_grid(sample):
    points = list(sft.sft_points(None))
    # Train includes one on-grid clean history and one sampled fault. Exclude conflict.
    # The validation clean history is off-grid, so retain an additional original prompt.
    assert [(m["split"], m["risk"], m["natural"], m["paired"]) for m, _, _ in points] == [
        ("train", 0.01, False, True),
        ("train", 0.1, True, True),
        ("train", 0.8, False, True),
        ("train", 0.8, True, False),
        ("validation", 0.01, False, True),
        ("validation", 0.1, False, True),
        ("validation", 0.8, False, True),
        ("validation", 0.2, True, False),
    ]
    for meta, prompt, env in points[:3]:
        assert env is points[0][2]
        public = json.loads(prompt.messages[1]["content"])
        assert public.pop("failure_rate") == meta["risk"]
        assert not {"teacher", "task_id", "split", "fault"} & public.keys()
        assert prompt.messages[-1]["role"] == "tool"
        assert prompt.messages[2:] == points[0][1].messages[2:]
        assert json.loads(prompt.messages[-1]["content"])["remaining_tokens"] == 4096 - 4 * 2
    assert points[0][0]["teacher"] == "count_orders"
    assert points[4][0]["teacher"] == "compute"
    assert points[5][0]["teacher"] == "count_orders"
    assert points[2][0]["teacher"] in ("count_orders", "query_replica")
    assert not points[3][0]["clean"]


def test_decline_partition_overlap_and_stale_prefix(sample, monkeypatch):
    sample.validation.append(0)
    with pytest.raises(ValueError, match="partition"):
        next(sft.sft_points(None))
    sample.validation.pop()
    monkeypatch.setattr(sft, "chat_ids", lambda *args: [91, 92, 93])
    with pytest.raises(ValueError, match="training prefix"):
        next(sft.sft_points(None))


def test_wrong_natural_control_fails(sample, monkeypatch):
    monkeypatch.setattr(sft, "_control", lambda *args: "unexpected")
    with pytest.raises(ValueError, match="original first decision"):
        list(sft.sft_points(None))
