"""Common dialogue updates and held-out token metrics for the two SFT arms."""

from collections.abc import Callable, Iterable, Iterator
from math import fsum, isfinite
from numbers import Real

from ..benchmark.store import digest, encode
from .qwen_tokens import EOS, training_example

SEED = 42
EPOCHS = 2
DIALOGUES_PER_UPDATE = 16
_SUBSETS = ("all", "required", "optional")


def protocol_spec() -> dict:
    return {
        "seed": SEED,
        "epochs": EPOCHS,
        "dialogues_per_update": DIALOGUES_PER_UPDATE,
        "order": "ascending SHA-256 of UTF-8 {seed}:{epoch}:{index}",
        "first_epoch": 1,
        "first_update": 1,
        "first_dialogue_index": 0,
        "drop_last": False,
        "normalization": "sum weighted target NLL / sum target weights over one update",
        "validation": {
            "loss": "unweighted mean NLL per target token including EOS",
            "subsets": list(_SUBSETS),
            "required": "selective weight 1",
            "optional": "selective weight 0",
        },
        "checkpoint": {
            "candidates": "end of every epoch",
            "minimize": "val_loss_required",
            "tie_break": "earliest epoch",
        },
    }


def _indices(indices):
    rows = list(indices)
    if not rows or any(type(i) is not int or i < 0 for i in rows) or len(set(rows)) != len(rows):
        raise ValueError("Expected distinct nonnegative dialogue indices")
    return rows


def update_groups(train_indices: Iterable[int]) -> Iterator[dict]:
    """Shuffle before masking. Each global update owns whole dialogues in both arms."""
    rows = _indices(train_indices)
    update = 0
    for epoch in range(1, EPOCHS + 1):
        order = sorted(rows, key=lambda i: digest(f"{SEED}:{epoch}:{i}".encode()))
        for start in range(0, len(rows), DIALOGUES_PER_UPDATE):
            update += 1
            group = order[start : start + DIALOGUES_PER_UPDATE]
            yield {"epoch": epoch, "update": update, "indices": group}


def update_examples(indices: Iterable[int], read_turns: Callable, arm: str) -> Iterator[dict]:
    """Accumulate one update across microbatches before normalizing and stepping."""
    for index in _indices(indices):
        for turn in read_turns(index):
            example = training_example(turn, arm)
            if example["loss_weights"][-1]:
                yield example


def _check_nll(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative NLL")


class ValidationLosses:
    """Score every held-out target, including optional actions in the selective run."""

    def __init__(self, validation_indices: Iterable[int]):
        self._remaining = set(_indices(validation_indices))
        self._targets = {}
        self._losses = {"required": [], "optional": []}

    def add_dialogue(self, index: int, turns: list[dict], token_nll_by_turn: Iterable):
        """Supply unfiltered turns and one NLL per generated token after causal alignment."""
        if type(index) is not int or index not in self._remaining or not turns:
            raise ValueError("Unexpected, duplicate or empty validation dialogue")
        pending = {"required": [], "optional": []}
        for turn, losses in zip(turns, token_nll_by_turn, strict=True):
            ids, start = turn["input_ids"], turn["prompt_length"]
            values = list(losses)
            if not 0 < start < len(ids) or ids[-1] != EOS or len(values) != len(ids) - start:
                raise ValueError("NLL span must cover exactly the assistant target including EOS")
            for value in values:
                _check_nll(value)
            weights = turn["loss"]
            if weights["full"] != 1 or weights["selective"] not in (0, 1):
                raise ValueError("Invalid primary supervision weights")
            key = "required" if weights["selective"] else "optional"
            pending[key].extend(values)
        self._targets[index] = digest(encode(turns))
        self._remaining.remove(index)
        for key, values in pending.items():
            self._losses[key].extend(values)

    def result(self) -> dict:
        if self._remaining or not all(self._losses.values()):
            raise ValueError("Incomplete validation dialogues or empty supervision subset")
        scores = {"val_targets_sha256": digest(encode(self._targets))}
        combined = self._losses["required"] + self._losses["optional"]
        for key, values in {"all": combined, **self._losses}.items():
            scores[f"val_tokens_{key}"] = len(values)
            scores[f"val_loss_{key}"] = fsum(values) / len(values)
        return scores


def select_checkpoint(records: Iterable[dict], *, expected_targets: str | None = None) -> int:
    """Choose the best epoch independently per arm, without Dev or Test signals."""
    scores = {}
    targets = set()
    for record in records:
        epoch = record.get("epoch")
        if type(epoch) is not int or epoch in scores or not 1 <= epoch <= EPOCHS:
            raise ValueError("Expected one checkpoint per epoch")
        for key in _SUBSETS:
            _check_nll(record.get(f"val_loss_{key}"))
        counts = tuple(record.get(f"val_tokens_{key}") for key in _SUBSETS)
        fingerprint = record.get("val_targets_sha256")
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)
            or (expected_targets is not None and fingerprint != expected_targets)
            or any(type(n) is not int or n <= 0 for n in counts)
            or counts[0] != counts[1] + counts[2]
        ):
            raise ValueError("Missing or invalid validation coverage")
        targets.add((fingerprint, counts))
        scores[epoch] = record["val_loss_required"]
    if len(scores) != EPOCHS or len(targets) != 1:
        raise ValueError("Every epoch must evaluate the same validation targets")
    return min(scores, key=lambda epoch: (scores[epoch], epoch))
