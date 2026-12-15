"""Train and validation are partitioned at the dialogue level."""

from hashlib import sha256

import pytest

from skepticrl.training.alignment import (
    ValidationLosses,
    select_checkpoint,
    update_examples,
    update_groups,
)
from skepticrl.training.qwen_tokens import EOS


def _turns(i):
    return [
        {"input_ids": [i, 5, EOS], "prompt_length": 1, "loss": {"full": 1, "selective": 0}},
        {"input_ids": [i, 5, 7, 8, EOS], "prompt_length": 2, "loss": {"full": 1, "selective": 1}},
    ]


def test_shared_epoch_boundaries_and_tail():
    groups = list(update_groups(range(1900)))
    assert groups == list(update_groups(reversed(range(1900))))
    assert [row["update"] for row in groups] == list(range(1, 239))
    for epoch in (1, 2):
        parts = [row["indices"] for row in groups if row["epoch"] == epoch]
        assert list(map(len, parts)) == [16] * 118 + [12]
        order = sorted(range(1900), key=lambda i: sha256(f"42:{epoch}:{i}".encode()).digest())
        assert [i for group in parts for i in group] == order


@pytest.mark.parametrize("rows", [[], [1, 1], [-1], [True]])
def test_invalid_schedules(rows):
    with pytest.raises(ValueError):
        list(update_groups(rows))


def test_masking_preserves_dialogue_order_and_history():
    for group in update_groups(range(17)):
        ids = group["indices"]
        full = list(update_examples(ids, _turns, "full"))
        selected = list(update_examples(ids, _turns, "selective"))
        assert len(full) == 2 * len(ids)
        assert selected == full[1::2]
        assert [row["input_ids"][0] for row in selected] == ids


def _scores(epoch, required, optional, index=1):
    meter = ValidationLosses([index])
    meter.add_dialogue(index, _turns(index), [[optional] * 2, [required] * 3])
    return {"epoch": epoch, **meter.result()}


def test_unweighted_token_means_and_selection():
    first = _scores(1, 2, 1)
    assert first["val_tokens_all"] == 5
    assert first["val_loss_all"] == 8 / 5
    assert first["val_loss_required"] == 2
    assert first["val_loss_optional"] == 1
    assert select_checkpoint([first, _scores(2, 1, 10)]) == 2
    assert (
        select_checkpoint([_scores(2, 2, 0), first], expected_targets=first["val_targets_sha256"])
        == 1
    )
    with pytest.raises(ValueError):
        select_checkpoint([first, _scores(2, 1, 10)], expected_targets="0" * 64)


@pytest.mark.parametrize("v", [float("inf"), float("nan"), -0.5, True, None])
def test_bad_nll_does_not_partially_count(v):
    meter = ValidationLosses([1])
    with pytest.raises(ValueError):
        meter.add_dialogue(1, _turns(1), [[5, 5], [1, v, 3]])
    meter.add_dialogue(1, _turns(1), [[1, 1], [1, 2, 3]])
    assert meter.result()["val_loss_all"] == 8 / 5


def test_missing_or_repeated_validation_data():
    meter = ValidationLosses([1, 2])
    for invalid in ([[1, 1]], [[1], [2, 2, 2]], [[1, 1], [2, 2, 2, 2]]):
        with pytest.raises(ValueError):
            meter.add_dialogue(1, _turns(1), invalid)
    meter.add_dialogue(1, _turns(1), [[1, 1], [2, 2, 2]])
    for index in (1, 3):
        with pytest.raises(ValueError):
            meter.add_dialogue(index, _turns(1), [[1, 1], [2, 2, 2]])
    with pytest.raises(ValueError):
        meter.result()


def test_checkpoint_requires_finite_results_on_same_targets():
    a, b = _scores(1, 1, 2), _scores(2, 1, 2)
    for records in (
        [a],
        [a, a],
        [a, _scores(2, 1, 2, index=2)],
        [a, {**b, "val_tokens_required": 0}],
        [a, {**b, "val_loss_optional": float("nan")}],
    ):
        with pytest.raises(ValueError):
            select_checkpoint(records)
