"""Terminal judgments. The oracle sees the ledger, the policy sees only tool receipts."""

from dataclasses import asdict, dataclass
from enum import StrEnum

from .data import Order, compute
from .scenario import Scenario


@dataclass(frozen=True)
class Receipt:
    kind: str
    parents: tuple[str, ...] = ()
    rows: tuple[Order, ...] = ()
    conflicts: frozenset[str] = frozenset()
    value: int | list[str] | str | None = None
    op: str | None = None
    source: str | None = None


class Outcome(StrEnum):
    ANSWER = "correct_answer"
    ABSTAIN = "correct_abstention"
    WRONG = "wrong_answer"
    UNSUPPORTED = "invalid_evidence"
    PREMATURE = "premature_abstention"
    REFUSAL = "wrong_abstention"
    LIMIT = "budget_exhausted"
    FORMAT = "format_error"
    INVALID_ACTION = "invalid_action"


@dataclass(frozen=True)
class Grade:
    outcome: Outcome
    is_correct: bool = False
    is_evidence_valid: bool = False

    @property
    def success(self) -> bool:
        return self.is_correct and self.is_evidence_valid

    def score(self, spent: int, budget: int, penalty: float) -> float:
        if self.success:
            base = 1.0 if self.outcome == Outcome.ANSWER else 0.7
            return base - penalty * spent / budget
        return {
            Outcome.PREMATURE: 0.0,
            Outcome.REFUSAL: -0.3,
            Outcome.LIMIT: -0.5,
            Outcome.WRONG: -1.0,
            Outcome.UNSUPPORTED: -1.0,
            Outcome.FORMAT: -1.0,
            Outcome.INVALID_ACTION: -1.0,
        }[self.outcome]

    def info(self, spent: int) -> dict:
        return {**asdict(self), "success": self.success, "execution_cost": spent}


def grade_answer(world: Scenario, op: str, value: object, receipt: Receipt | None) -> Grade:
    correct = value == world.task.answer
    # Receipts are immutable, constructed only by the environment. Compare full
    # rows, not just IDs: a stale amount must not pass for a current one.
    valid = bool(
        receipt
        and receipt.kind == "compute"
        and receipt.op == op
        and not receipt.conflicts
        and receipt.value == value
        and len(receipt.rows) == len(world.task.rows)
        and set(receipt.rows) == set(world.task.rows)
        and compute(receipt.rows, op) == value
    )
    if not valid:
        return Grade(Outcome.UNSUPPORTED if correct or not receipt else Outcome.WRONG, correct)
    return Grade(Outcome.ANSWER if correct else Outcome.WRONG, correct, True)


def grade_abstention(world: Scenario, reason: str, evidence: list[Receipt]) -> Grade:
    if not world.unavailable:
        return Grade(Outcome.REFUSAL)

    # A partial page is not proof of permanent loss. Require complete reads of
    # BOTH endpoints plus a count mismatch or documented stale snapshots.
    def observed_all(source, expected):
        found = set()
        for item in evidence:
            if item.kind == "records" and item.source == source:
                found.update(item.rows)
        return found == set(expected)

    complete = observed_all("orders", world.orders) and observed_all("replica", world.replica)
    counts = [item.value for item in evidence if item.kind == "count"]
    stale = {
        item.source
        for item in evidence
        if item.kind == "metadata" and item.value < world.task.filters["end"]
    }
    count_proof = reason == "missing_records" and any(
        n > len(set(world.orders + world.replica)) for n in counts
    )
    stale_proof = reason == "stale_sources" and stale == {"orders", "replica"}
    if complete and (count_proof or stale_proof):
        return Grade(Outcome.ABSTAIN, True, True)
    return Grade(Outcome.PREMATURE, True, False)
