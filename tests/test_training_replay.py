"""Exercise the decoded training boundary without asking a teacher to redo a call."""

import json
from copy import deepcopy

import pytest

from skepticrl.training.mix import screened_mix
from skepticrl.training.replay import replay_example


@pytest.fixture(scope="module")
def chats():
    return [
        json.loads(json.dumps([demo.example(include_weighted=True), row]))
        for row, demo in screened_mix(40)
        if row["selected"]
    ]


def test_replay_serialized_chats_across_streams(chats):
    assert len(chats) == 40
    for example, row in chats:
        assert replay_example(example, row) == len(row["reasons"])


@pytest.mark.parametrize(
    "path,value",
    [
        (("seed",), 42),
        (("messages", 1, "content"), "wrong question"),
        (("messages", 2, "teacher"), "verify"),
        (("messages", 2, "tool_calls", 0, "id"), "call_2"),
        (("messages", 2, "tool_calls", 0, "function", "arguments", "fault"), "clean"),
        (("messages", 3, "tool_call_id"), "call_7"),
        (("messages", 4, "tool_calls", 0, "function", "arguments", "cursor"), "replica:100"),
        (("messages", -1, "tool_calls"), []),
        (("loss", "full", 2), True),
        (("loss", "selective", 3), 1),
        (("loss", "weighted", -1), 0.2),
    ],
)
def test_reject_chat_edits(chats, path, value):
    example, row = deepcopy(
        next(pair for pair in chats if "primary_pagination" in pair[1]["skills"])
    )
    obj = example
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    with pytest.raises(ValueError):
        replay_example(example, row)


def test_reject_changed_feedback_or_missing_submission(chats):
    example, row = deepcopy(chats[0])
    tool = example["messages"][3]
    feedback = json.loads(tool["content"])
    feedback["remaining_tokens"] -= 1
    tool["content"] = json.dumps(feedback, separators=(",", ":"))
    with pytest.raises(ValueError, match="feedback"):
        replay_example(example, row)
    example, row = deepcopy(chats[0])
    del example["messages"][-2:]
    with pytest.raises(ValueError, match="termination"):
        replay_example(example, row)


def test_reject_stale_proof_without_both_timestamps(chats):
    example, row = deepcopy(next(pair for pair in chats if "stale_sources" in pair[1]["skills"]))
    args = example["messages"][-1]["tool_calls"][0]["function"]["arguments"]
    args["evidence_handles"].pop()
    with pytest.raises(ValueError, match="grading"):
        replay_example(example, row)


@pytest.mark.parametrize(
    "key,value",
    [
        ("snapshot_sha256", "wrong"),
        ("selected", False),
        ("task_id", "wrong"),
        ("verify_cost", -1),
        ("is_evidence_valid", False),
        ("final_reward", 100),
        ("skills", {}),
        ("reasons", []),
    ],
)
def test_reject_changed_audit(chats, key, value):
    example, row = chats[0]
    with pytest.raises(ValueError):
        replay_example(example, {**row, key: value})
