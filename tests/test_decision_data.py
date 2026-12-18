"""Audit continuation rows, unshifted decision indices and the actual causal loss."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import decision_data as dd
from skepticrl.training import decision_plan, qwen_tokens


def _turn(*name, optional=True):
    return {
        "input_ids": [1, 1, 2, 3, *name, 7, qwen_tokens.EOS],
        "prompt_length": 2,
        "loss": {"full": 1, "selective": int(not optional)},
    }


@pytest.fixture
def data():
    dialogs = [
        [_turn(4), _turn(5, 6)],  # direct compute followed by an optional count
        [_turn(5, 6)],  # count first
        [_turn(5, 6, optional=False)],  # instructed count
        [_turn(4)],  # validation
    ]
    groups = [{"epoch": 1, "update": 1, "indices": [0, 1, 2]}]
    targets = digest(encode({3: digest(encode(dialogs[3]))}))
    return dd.DecisionData(groups, [3], dialogs.__getitem__, targets, {0: (0, 4), 1: (0, 4)})


def test_frozen_arms_preserve_all_targets_and_change_only_the_first_name_token(data):
    assert dd.public_plan()["loss"]["weights"] == {"continued_full": 1, "decision_weighted": 10}
    original = deepcopy(data.read(0))
    ordinary = list(data.examples(data.groups[0], "continued_full"))
    weighted = list(data.examples(data.groups[0], "decision_weighted"))
    assert [r["decision_index"] for r in weighted] == [4, None, 4, None]
    assert [r["loss_weights"] for r in weighted] == [
        [0, 0, 1, 1, 10, 1, 1],
        [0, 0, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 10, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1, 1],
    ]
    for a, b in zip(ordinary, weighted, strict=True):
        assert a["loss_weights"] == [0, 0] + [1] * (len(a["input_ids"]) - 2)
        assert a == {**b, "loss_weights": a["loss_weights"]}
        assert a["labels"] == [-100, -100] + a["input_ids"][2:]
    assert data.read(0) == original


@pytest.mark.parametrize("position", [(0, 1), (0, 6), (3, 4), (-1, 4)])
def test_reject_context_eos_or_unknown_turn(data, position):
    data.positions[0] = position
    with pytest.raises(ValueError, match="non-EOS"):
        list(data.examples(data.groups[0], "decision_weighted"))


def test_reject_incorrect_arm_split_and_mask(data):
    with pytest.raises(ValueError, match="arm"):
        list(data.examples(data.groups[0], "weighted"))
    with pytest.raises(ValueError, match="Held-out"):
        list(data.examples({"indices": [3]}, "continued_full"))
    data.read(0)[0]["loss"]["full"] = 0
    with pytest.raises(ValueError, match="complete Full"):
        list(data.examples(data.groups[0], "decision_weighted"))


def test_audit_detects_wrong_targets_despite_correct_denominator(data, monkeypatch):
    frozen = {
        "training": {"val_targets_sha256": data.target_hash},
        "coverage": {
            "schedule_sha256": digest(encode(data.groups)),
            "decision_positions_sha256": digest(encode([[0, 0, 4], [1, 0, 4]])),
            "denominator_all_updates": {"continued_full": 23, "decision_weighted": 41},
            "calls": 4,
            "targets": 23,
            "forward_tokens": 31,
            "first_decisions": 2,
            "dialogues": 3,
        },
    }
    monkeypatch.setattr(decision_plan, "PLAN_SHA256", digest(encode(frozen)))
    assert dd.audit(data, frozen)["arms"]["decision_weighted"]["weight_sum"] == 41
    data.positions[1] = (0, 5)
    with pytest.raises(ValueError, match="positions"):
        dd.audit(data, frozen)
    data.positions[1] = (0, 4)
    original = data.examples

    def shifted(group, arm):
        for row in original(group, arm):
            weights = row["loss_weights"]
            weights[3], weights[4] = weights[4], weights[3]
            yield row

    monkeypatch.setattr(data, "examples", shifted)
    with pytest.raises(ValueError, match="row changed"):
        dd.audit(data, frozen)
    data.read(3)[0]["input_ids"][0] = 0
    with pytest.raises(ValueError, match="held-out"):
        dd.audit(data, frozen)


def test_gradient_matches_dense_next_token_loss_normalized_once_per_update(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from skepticrl.training import lora

    # Compress the vocabulary. Predict token i with logits at i-1.
    monkeypatch.setattr(qwen_tokens, "EOS", 8)
    monkeypatch.setattr(lora, "EOS", 8)
    group = {"indices": [0]}
    turns = [_turn(5, 6), _turn(4)]
    data = dd.DecisionData([group], [], lambda _: turns, "", {0: (0, 4)})

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.zeros(8, 9))

        def forward(self, *, logits_to_keep, **kwargs):
            return SimpleNamespace(logits=self.table[logits_to_keep].unsqueeze(0))

    model = Probe()
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    config = {"learning_rate": 1, "warmup_steps": 1, "max_grad_norm": 100, "micro_batch_size": 1}
    update = lora.train_update(
        model, optimizer, data.examples(group, "decision_weighted"), config, 1
    )
    assert update["labels"] == 11 and update["weight_sum"] == 20
    reference = torch.zeros_like(model.table, requires_grad=True)
    logp = reference.log_softmax(-1)
    loss = 0
    for i, turn in enumerate(turns):
        for j, target in enumerate(turn["input_ids"][2:], start=2):
            loss -= logp[j - 1, target] * (10 if (i, j) == (0, 4) else 1)
    (loss / 20).backward()
    torch.testing.assert_close(model.table.detach(), -reference.grad)
