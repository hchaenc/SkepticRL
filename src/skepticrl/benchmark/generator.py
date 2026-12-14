"""Deterministic, split-disjoint experimenter inputs. Never pass Case to a policy."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from random import Random
from typing import TypeVar

from ..e0 import COST_GRID, REPLICA_PAGE, evaluate
from ..scenario import OPS, RISK_GRID, SLACK

SPLITS = ("train", "dev", "test", "ood")
# Counts are triplets, individual observable cases, individual deployment draws.
_SIZES = {
    "train": (0, 0, 1000),
    "dev": (100, 100, 500),
    "test": (300, 300, 1000),
    "ood": (300, 0, 0),
}
_HIDDEN = (("truncation", "unrecoverable"), ("stale", "unrecoverable_stale"))
_OBSERVABLE = ("clean", "duplicates", "conflict")
_T = TypeVar("_T")


@dataclass(frozen=True)
class Case:
    task_id: str
    group_id: str | None
    track: str
    options: dict


def _balanced(rng: Random, values: Sequence[_T], size: int) -> list[_T]:
    """Repeat strata equally, assign remainder without replacement, then shuffle."""
    repeats, remainder = divmod(size, len(values))
    entries = list(values) * repeats + rng.sample(values, remainder)
    rng.shuffle(entries)
    return entries


def _paired_risks(rng: Random, regimes: list[tuple[str, int]]) -> list[float]:
    """Stratify over the verification region of the simplified 100/120 E0 tree."""
    decks = {}
    for (tier, cost), size in Counter(regimes).items():
        # One primary page, count, metadata and two replica pages in the reference.
        budget = 1 + cost + 1 + 2 * REPLICA_PAGE + SLACK[tier]
        eligible = [
            risk
            for risk in RISK_GRID
            if evaluate(risk, cost, budget)["optimal"].action in ("count", "replica")
        ]
        if not eligible:
            raise ValueError(f"No E0 verification cells for {tier=} and {cost=}")
        decks[tier, cost] = _balanced(rng, eligible, size)
    return [decks[regime].pop() for regime in regimes]


def cases(split: str, *, small: bool = False) -> list[Case]:
    """Build a shuffled manifest. One seed names one ledger or matched triplet.

    Every split owns 100k seeds. Smoke tests use the upper half of each block.
    Deployment draws are never filtered by realized fault or policy outcome.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, expected one of {SPLITS}")
    base = (SPLITS.index(split) + 1) * 100_000 + (50_000 if small else 0)
    rng = Random(f"design:{base}")
    ids = Random(f"ids:{base}")
    prices = range(11, 15) if split == "ood" else COST_GRID
    template = "held_out" if split == "ood" else "standard"
    result = []
    tracks = ("paired", "observable", "deployment")
    for slot, (track, size) in enumerate(zip(tracks, _SIZES[split], strict=True)):
        if not size:
            continue
        if small:
            size = (2, 6, 10)[slot]
        ops = _balanced(rng, OPS, size)
        regimes = _balanced(rng, list(product(SLACK, prices)), size)
        if track == "paired":
            branches = [("clean", *family) for family in _balanced(rng, _HIDDEN, size)]
            risks = _paired_risks(rng, regimes)
        else:
            risks = _balanced(rng, RISK_GRID, size)
            if track == "observable":
                branches = [(fault,) for fault in _balanced(rng, _OBSERVABLE, size)]
            else:
                branches = [("sample",)] * size

        for i, (tier, cost) in enumerate(regimes):
            options = {
                "seed": base + slot * 10_000 + i,
                "op": ops[i],
                "budget": tier,
                "count_cost": cost,
                "failure_rate": "train" if split == "train" else risks[i],
                "template": template,
            }
            group = None
            if track == "paired":
                options.update(visible=100, missing=20)
                group = ids.randbytes(12).hex()
            for fault in branches[i]:
                result.append(
                    Case(ids.randbytes(12).hex(), group, track, {**options, "fault": fault})
                )
    rng.shuffle(result)
    return result
