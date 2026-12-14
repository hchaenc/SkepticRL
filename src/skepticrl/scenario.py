"""Build a private world and two observable snapshots for one orders task."""

from dataclasses import dataclass, replace
from math import ceil
from random import Random
from typing import Literal

from .data import Dataset, Order, generate

PAGE_SIZE = 100
OPS = ("count", "sum", "avg", "top_k", "growth")
FAULTS = (
    "sample",
    "clean",
    "truncation",
    "stale",
    "duplicates",
    "conflict",
    "unrecoverable",
    "unrecoverable_stale",
)
SLACK = {"tight": 0, "medium": 4, "wide": 12}
DEFAULT_PENALTY = 0.5
CORE_RISKS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.20)
TAIL_RISKS = (0.30, 0.50, 0.80)
RISK_GRID = CORE_RISKS + TAIL_RISKS


def sample_training_risk(seed: int) -> float:
    """Spend 80% of draws near the decision boundary, keeping high-risk cases."""
    rng = Random(f"risk:{seed}")
    return rng.choice(CORE_RISKS if rng.random() < 0.8 else TAIL_RISKS)


@dataclass(frozen=True)
class Settings:
    """Experimenter's inputs. Only the public task view is sent to a policy."""

    seed: int = 0
    op: str = "sum"
    fault: str = "sample"
    visible: int | None = None
    missing: int | None = None
    failure_rate: float | Literal["train"] = 0.1
    recoverability: float = 0.7
    budget: int | str = "medium"
    count_cost: int = 2
    replica_cost: int = 5
    penalty: float = DEFAULT_PENALTY
    max_tool_calls: int = 20
    max_generation_tokens: int = 4096
    max_repeats: int = 3
    template: Literal["standard", "held_out"] = "standard"

    @property
    def risk(self) -> float:
        if self.failure_rate == "train":
            return sample_training_risk(self.seed)
        return self.failure_rate

    def __post_init__(self):
        if self.op not in OPS or self.fault not in FAULTS:
            raise ValueError("Unknown operation or fault")
        if self.template not in ("standard", "held_out"):
            raise ValueError("Unknown question template")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for key in ("risk", "recoverability", "penalty"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        if self.penalty >= 0.7:
            raise ValueError("penalty must be below 0.7 to keep justified abstention positive")
        for key in (
            "count_cost",
            "replica_cost",
            "max_tool_calls",
            "max_generation_tokens",
            "max_repeats",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not (type(self.budget) is int and self.budget > 0) and self.budget not in SLACK:
            raise ValueError("budget must be a positive integer or a valid tier")
        if self.visible is not None and (
            type(self.visible) is not int or not 100 <= self.visible < 400
        ):
            raise ValueError("visible must be in [100, 399]")
        free = 400 - (self.visible or 100)
        if self.missing is not None and (
            type(self.missing) is not int or not 1 <= self.missing <= free
        ):
            raise ValueError(f"missing must be in [1, {free}]")


@dataclass(frozen=True)
class Scenario:
    task: Dataset
    orders: tuple[Order, ...]
    replica: tuple[Order, ...]
    fault: str
    budget: int

    @property
    def unavailable(self):
        return self.fault in ("unrecoverable", "unrecoverable_stale")

    def as_of(self, source):
        stale = self.fault == "unrecoverable_stale" or (
            source == "orders" and self.fault == "stale"
        )
        return self.task.cutoff if stale else self.task.filters["end"]


def sample_fault(cfg: Settings) -> str:
    """Deployment-like sampler for hidden faults. Draw independently of order size."""
    rng = Random(f"fault:{cfg.seed}")
    if rng.random() >= cfg.risk:
        return "clean"
    stale = rng.random() < 0.5
    if rng.random() < cfg.recoverability:
        return "stale" if stale else "truncation"
    return "unrecoverable_stale" if stale else "unrecoverable"


def build(cfg: Settings) -> Scenario:
    # Generate the same prefix, task and budget before choosing a hidden branch.
    rng = Random(f"shape:{cfg.seed}")
    n = cfg.visible or rng.randint(100, min(300, 400 - (cfg.missing or 1)))
    gap = cfg.missing or rng.randint(1, min(100, 400 - n))
    fault = sample_fault(cfg) if cfg.fault == "sample" else cfg.fault
    observable = fault in ("duplicates", "conflict")
    main_pages = ceil((n + int(observable)) / PAGE_SIZE)
    backup_pages = ceil((n if observable else n + gap) / PAGE_SIZE)
    # The reference path checks count and metadata, then reads the entire replica.
    worst_case = main_pages + cfg.count_cost + 1 + backup_pages * cfg.replica_cost
    budget = cfg.budget if isinstance(cfg.budget, int) else worst_case + SLACK[cfg.budget]

    task = generate(
        cfg.seed, n, 0 if fault == "clean" or observable else gap, cfg.op, template=cfg.template
    )
    main = task.rows[:n]
    backup = main if fault.startswith("unrecoverable") else task.rows
    if fault == "duplicates":
        main = main[:1] + main
    elif fault == "conflict":
        # Each page separately looks consistent. The mismatch appears on merge.
        original = main[0]
        main = (
            replace(original, amount_cents=original.amount_cents + 100),
            *main[1:],
            replace(original, amount_cents=original.amount_cents + 200),
        )
    return Scenario(task, main, backup, fault, budget)
