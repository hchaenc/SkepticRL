"""Build and audit both Week 4D continuations without allocating a model."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..benchmark.store import digest, encode
from . import decision_plan
from .qwen_tokens import training_example

_DATA = Path("docs/data")


def _audit_record():
    return json.loads((_DATA / "sft-decision-audit.json").read_bytes())


def public_plan():
    """Check the plan and its bound diagnostic without opening private inputs."""
    frozen = json.loads((_DATA / "decision-sft-plan.json").read_bytes())
    decision_plan.check_frozen(frozen, _audit_record())
    return frozen


@dataclass
class DecisionData:
    groups: list[dict]
    validation: list[int]
    read: Callable[[int], list[dict]]
    target_hash: str
    positions: dict[int, tuple[int, int]]

    def examples(self, group, arm):
        """Preserve all Full labels. The causal loss shifts labels and weights together."""
        if arm not in decision_plan.ARMS:
            raise ValueError("Unknown continuation arm")
        for index in group["indices"]:
            if index in self.validation:
                raise ValueError("Held-out dialogue in continuation")
            turns = self.read(index)
            first, pos = self.positions.get(index, (None, None))
            if index in self.positions and (
                type(first) is not int
                or not 0 <= first < len(turns)
                or type(pos) is not int
                or not turns[first]["prompt_length"] <= pos < len(turns[first]["input_ids"]) - 1
            ):
                raise ValueError("First decision must point inside a non-EOS target")
            for i, turn in enumerate(turns):
                if turn["loss"]["full"] != 1:
                    raise ValueError("Continuation requires complete Full supervision")
                row = training_example(turn, "full")
                row["decision_index"] = pos if i == first else None
                if i == first:
                    row["loss_weights"][pos] = decision_plan.ARMS[arm]
                yield row


def load():
    """Bind the private token stream, Full 238 files and selected positions to 4D.0."""
    frozen = public_plan()
    rebuilt, plan, positions = decision_plan.prepare(_audit_record())
    if encode(rebuilt) != encode(frozen):
        raise ValueError("Continuation inputs disagree with the frozen plan")
    return frozen, DecisionData(
        plan.groups[: decision_plan.UPDATES],
        plan.validation,
        plan.read,
        plan.target_hash,
        positions,
    )


def _originals(data, group):
    for index in group["indices"]:
        for i, turn in enumerate(data.read(index)):
            yield index, i, turn


def audit(data, frozen):
    """Audit emitted rows against the original spans, including each update denominator."""
    if digest(encode(frozen)) != decision_plan.PLAN_SHA256:
        raise ValueError("Invalid frozen continuation plan")
    coverage = frozen["coverage"]
    targets = {i: digest(encode(data.read(i))) for i in data.validation}
    if (
        digest(encode(data.groups)) != coverage["schedule_sha256"]
        or digest(encode(targets)) != data.target_hash
        or data.target_hash != frozen["training"]["val_targets_sha256"]
    ):
        raise ValueError("Continuation schedule or held-out targets changed")

    totals = {name: Counter() for name in decision_plan.ARMS}
    selected = []
    for group in data.groups:
        rows = [data.examples(group, arm) for arm in totals]
        for (index, i, turn), control, weighted in zip(_originals(data, group), *rows, strict=True):
            ids, prefix = turn["input_ids"], turn["prompt_length"]
            n = len(ids) - prefix
            pos = control["decision_index"]
            if pos is not None:
                selected.append([index, i, pos])
            for row, (arm, multiplier) in zip(
                (control, weighted), decision_plan.ARMS.items(), strict=True
            ):
                weights = [0] * prefix + [1] * n
                if pos is not None:
                    weights[pos] = multiplier
                if (
                    row["decision_index"] != pos
                    or row["input_ids"] != ids
                    or row["attention_mask"] != [1] * len(ids)
                    or row["labels"] != [-100] * prefix + ids[prefix:]
                    or row["loss_weights"] != weights
                ):
                    raise ValueError("Continuation row changed outside the first decision")
                totals[arm].update(
                    calls=1, forward_tokens=len(ids), targets=n, weight_sum=sum(row["loss_weights"])
                )
    if (
        len(selected) != coverage["first_decisions"]
        or digest(encode(selected)) != coverage["decision_positions_sha256"]
    ):
        raise ValueError("Continuation decision positions differ from the freeze")
    for arm, counts in totals.items():
        if counts != {
            **{k: coverage[k] for k in ("calls", "forward_tokens", "targets")},
            "weight_sum": coverage["denominator_all_updates"][arm],
        }:
            raise ValueError("Continuation totals differ from the freeze")
    return {
        "updates": len(data.groups),
        "dialogues": coverage["dialogues"],
        "validation_dialogues": len(data.validation),
        "first_decisions": len(selected),
        "arms": {arm: dict(counts) for arm, counts in totals.items()},
    }
