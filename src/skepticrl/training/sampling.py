"""Indexable training scenarios. Only the trusted driver may inspect a Case."""

from collections.abc import Sequence
from hashlib import sha256
from random import Random
from typing import TypeVar

from ..benchmark.generator import Case
from ..e0 import COST_GRID
from ..scenario import OPS, PAGE_SIZE, RISK_GRID, SLACK

_CAPACITY = 1_000_000
_BASES = {"sft": 1_000_000, "rl": 2_000_000}
_CLASSES = (
    ("clean",),
    ("truncation", "stale", "duplicates", "conflict"),
    ("unrecoverable", "unrecoverable_stale"),
)
_T = TypeVar("_T")


def _draw(name: str, index: int, values: Sequence[_T]) -> _T:
    """Shuffle each block independently, so an arbitrary slice needs no earlier draws."""
    block, position = divmod(index, len(values))
    rng = Random(f"training:{name}:{block}")
    return rng.sample(values, len(values))[position]


def _sft(index: int) -> dict:
    family = _draw("class", index, _CLASSES)
    slot = index // len(_CLASSES)
    fault = _draw(f"fault:{family[0]}", slot, family)

    # Each fault gets short and long ledgers. A full single page exercises replica
    # pagination when recoverable. Clean and unavailable cases also keep a latent
    # gap so the environment budgets all hidden branches by the same rule.
    occurrence = slot // len(family)
    pages = _draw(f"pages:{fault}", occurrence, (1, 2, 3))
    rng = Random(f"training:shape:{index}")
    visible = (
        PAGE_SIZE if pages == 1 else rng.randint((pages - 1) * PAGE_SIZE + 1, pages * PAGE_SIZE)
    )
    return {
        "fault": fault,
        "visible": visible,
        "missing": rng.randint(1, PAGE_SIZE),
        "failure_rate": _draw("sft:risk", slot, RISK_GRID),
    }


def plan_cases(mode: str, n: int, *, offset: int = 0) -> list[Case]:
    """Return deterministic training cases in [offset, offset + n).

    SFT balances clean, repairable and unavailable scenarios. Its advertised
    risks are training features. RL draws hidden faults from the original
    calibrated sampler at environment construction without inspecting outcomes.
    Pass only the public reset and tool observations to a teacher or student.
    """
    if not isinstance(mode, str) or mode not in _BASES:
        raise ValueError("Training mode must be sft or rl")
    if type(n) is not int or n <= 0 or type(offset) is not int or offset < 0:
        raise ValueError("Use a positive integer n and a nonnegative integer offset")
    if offset + n > _CAPACITY:
        raise ValueError(f"Requested range exceeds {_CAPACITY} cases per mode")

    result = []
    for i in range(offset, offset + n):
        seed = _BASES[mode] + i
        # Share economic conditions across each three-class SFT block. Each
        # ledger still has its own seed and can be used as an independent task.
        slot = i // len(_CLASSES) if mode == "sft" else i
        options = {
            "seed": seed,
            "op": _draw(f"{mode}:op", slot, OPS),
            "budget": _draw(f"{mode}:budget", slot, tuple(SLACK)),
            "count_cost": _draw(f"{mode}:cost", slot, COST_GRID),
            "template": "standard",
        }
        if mode == "sft":
            options.update(_sft(i))
        else:
            options.update(fault="sample", failure_rate="train")
        task_id = sha256(f"training:{seed}".encode()).hexdigest()[:24]
        result.append(Case(task_id, None, mode, options))
    return result
