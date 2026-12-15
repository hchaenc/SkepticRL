"""Check the same public dialogues under full, selective and optional weighted supervision."""

import json

import pytest

from skepticrl import make
from skepticrl.training.dialogue import demonstrate
from skepticrl.training.supervision import message_weights


@pytest.mark.parametrize(
    "lesson,fault,risk,price,optional",
    [
        ("standard", "clean", 0.01, 8, ["compute"]),
        ("standard", "clean", 0.8, 1, ["count_orders"]),
        ("standard", "clean", 0.8, 10, ["query_replica", "count_orders"]),
        ("standard", "conflict", 0.8, 1, ["count_orders"]),
        ("verify", "unrecoverable", 0.8, 5, []),
        ("freshness", "unrecoverable_stale", 0.8, 5, []),
    ],
)
def test_message_weights_on_replayed_calls(lesson, fault, risk, price, optional):
    env = make(visible=100, missing=10, fault=fault, failure_rate=risk, count_cost=price)
    demo = demonstrate(env, lesson)
    assert demo.trace[-1]["info"]["success"]
    pilot = demo.example()
    example = json.loads(json.dumps(demo.example(include_weighted=True)))
    loss = example["loss"]
    assert set(loss) == {"full", "selective", "weighted"}
    assert len(loss["weighted"]) == len(example["messages"])
    discounted = []
    for i, msg in enumerate(example["messages"]):
        weights = (loss["full"][i], loss["selective"][i], loss["weighted"][i])
        if msg["role"] != "assistant":
            assert weights == (0, 0, 0)
        elif loss["weighted"][i] == 0.2:
            discounted.append(msg["tool_calls"][0]["function"]["name"])
            assert weights == (1, 0, 0.2)
        else:
            assert weights == (1, 1, 1)
    assert discounted == optional
    loss.pop("weighted")
    assert example == pilot == demo.example()


@pytest.mark.parametrize("reasons", [[], ["terminal", "merge"], ["unknown"]])
def test_rejects_missing_extra_or_unknown_turn_labels(reasons):
    with pytest.raises(ValueError):
        message_weights([{"role": "assistant"}], reasons, include_weighted=True)
