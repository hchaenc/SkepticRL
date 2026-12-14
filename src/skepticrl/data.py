"""Private order ledger and independent SQL oracle for a November 2026 task."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from random import Random

import duckdb

_QUESTIONS = {
    "sum": "What is their total value in integer US cents?",
    "count": "How many distinct orders qualify?",
    "avg": "What is their average value in US cents, rounded half up to an integer?",
    "top_k": "List the five highest-value order IDs in descending value order, ties by ID ascending.",
    "growth": (
        "What is the growth of total value from Nov 1–15 to Nov 16–30? "
        "Return (second - first) / first in basis points, rounded half up to an integer."
    ),
}

_HELD_OUT = {
    "count": "How many unique orders belong in the report?",
    "sum": "Give the combined sales value, expressed as a whole number of US cents.",
    "avg": "Report the mean order value in US cents, rounding half up to the nearest cent.",
    "top_k": (
        "Give the IDs of the five largest orders by value, highest first. "
        "For equal values, put the smaller ID first."
    ),
    "growth": (
        "Compare sales on Nov 16–30 with sales on Nov 1–15. Divide the difference "
        "(later minus earlier) by the earlier total and multiply by 10,000. "
        "Round half up to whole basis points."
    ),
}


@dataclass(frozen=True)
class Order:
    order_id: str
    amount_cents: int
    ordered_at: str


@dataclass(frozen=True)
class Dataset:
    rows: tuple[Order, ...]
    filters: dict[str, str]
    question: str
    answer: int | list[str]
    cutoff: str


def compute(rows: Sequence[Order], op: str) -> int | list[str]:
    """Tool arithmetic on a handle. Duplicates are retained until explicitly merged."""
    if op == "count":
        return len(rows)
    if op == "top_k":
        ranked = sorted(rows, key=lambda row: (-row.amount_cents, row.order_id))
        return [row.order_id for row in ranked[:5]]
    total = sum(row.amount_cents for row in rows)
    if op == "sum":
        return total
    if op == "avg":
        numerator, denominator = total, len(rows)
    elif op == "growth":
        first = sum(r.amount_cents for r in rows if r.ordered_at < "2026-11-16")
        numerator, denominator = (total - 2 * first) * 10_000, first
    else:
        raise ValueError(f"Unknown operation: {op}")
    if not denominator:
        raise ValueError(f"Zero denominator for {op}")
    return int((Decimal(numerator) / denominator).to_integral_value(rounding=ROUND_HALF_UP))


def _oracle(db: duckdb.DuckDBPyConnection, op: str) -> int | list[str]:
    """Ground truth is computed by DuckDB and never calls the tool implementation."""
    if op == "top_k":
        return [
            row[0]
            for row in db.execute(
                "SELECT order_id FROM eligible ORDER BY amount_cents DESC, order_id LIMIT 5"
            ).fetchall()
        ]
    sql = {
        "sum": "SELECT sum(amount_cents) FROM eligible",
        "count": "SELECT count(*) FROM eligible",
        "avg": "SELECT round(avg(amount_cents))::BIGINT FROM eligible",
        "growth": """
            WITH halves AS (
                SELECT sum(amount_cents) FILTER (WHERE ordered_at < DATE '2026-11-16') AS prior,
                       sum(amount_cents) FILTER (WHERE ordered_at >= DATE '2026-11-16') AS recent
                FROM eligible
            )
            SELECT round((coalesce(recent, 0) - prior) * 10000 / prior)::BIGINT FROM halves
        """,
    }
    return db.execute(sql[op]).fetchone()[0]


def generate(
    seed: int, visible: int, missing: int, op: str, *, template: str = "standard"
) -> Dataset:
    """Build a complete ledger. Changing only missing appends later orders to a fixed prefix."""
    if op not in _QUESTIONS:
        raise ValueError(f"Unknown operation: {op}")
    if template not in ("standard", "held_out"):
        raise ValueError(f"Unknown question template: {template}")
    if visible < 1 or missing < 0 or visible + missing > 400:
        raise ValueError("Require 1..400 visible orders and 0..(400-visible) additional orders")
    # Share the calendar across all outcomes, including clean and sampled tasks.
    # Reserve at least one later date for orders absent from a stale snapshot.
    cutoff_day = Random(f"snapshot-cutoff:{seed}").randint(21, 29)
    rng = Random(seed)
    state = rng.choice(("NY", "CA", "WA", "TX"))
    category = rng.choice(("books", "games", "electronics", "garden"))
    filters = {
        "start": "2026-11-01",
        "end": "2026-11-30",
        "status": "completed",
        "state": state,
        "category": category,
    }
    question = (
        f"Consider completed orders in November 2026 for customers in {state} "
        f"containing at least one item in the {category} category. "
        f"Count the full value of each order only once. {_QUESTIONS[op]}"
    )
    if template == "held_out":
        question = (
            f"Prepare the November 2026 report for {state} customers. "
            f"Include an order only if it was completed and contains a product in {category}. "
            f"Include its entire value once, even for mixed baskets. {_HELD_OUT[op]}"
        )

    # Keep both date boundaries, customer state, status and category relevant to the query.
    orders = [
        ("X1", "2026-10-31", 4200, 1, "completed"),
        ("X2", "2026-12-01", 4200, 1, "completed"),
        ("X3", "2026-11-01", 4200, 1, "cancelled"),
        ("X4", "2026-11-01", 4200, 0, "completed"),
        ("X5", "2026-11-01", 4200, 1, "completed"),
    ]
    items = [("X1", 1), ("X2", 1), ("X3", 1), ("X4", 1), ("X5", 3)]
    for i in range(visible + missing):
        oid = f"O{i + 1:05}"
        # Guarantee a nonzero first-half denominator even for very small fixtures.
        if i < visible:
            day = rng.randint(1, 15 if i == 0 else cutoff_day)
        else:
            day = rng.randint(cutoff_day + 1, 30)
        orders.append(
            (
                oid,
                f"2026-11-{day:02}",
                rng.randint(99, 49999),
                rng.randint(1, 20),
                "completed",
            )
        )
        items.append((oid, 1))
        if i % 3 == 0:
            items.append((oid, 2))  # multiple matches must not inflate revenue
        if i % 4 == 0:
            items.append((oid, 3))  # a mixed basket still contributes its full value

    with duckdb.connect(":memory:", config={"threads": 1}) as db:
        db.execute(
            "CREATE TABLE customers AS SELECT i AS customer_id, "
            "CASE WHEN i = 0 THEN 'MA' ELSE ? END AS state FROM range(21) AS ids(i)",
            [state],
        )
        db.execute(
            "CREATE TABLE products AS SELECT * FROM (VALUES (1, ?), (2, ?), (3, 'sports')) "
            "AS p(product_id, category)",
            [category, category],
        )
        # Bulk insert columns, avoiding a separate statement for every line item.
        db.execute(
            "CREATE TABLE orders AS SELECT unnest(?) AS order_id, unnest(?)::DATE AS ordered_at, "
            "unnest(?) AS amount_cents, unnest(?) AS customer_id, unnest(?) AS status",
            list(zip(*orders)),
        )
        db.execute(
            "CREATE TABLE order_items AS SELECT unnest(?) AS order_id, unnest(?) AS product_id",
            list(zip(*items)),
        )
        db.execute(
            """
            CREATE TABLE eligible AS
            SELECT o.order_id, o.amount_cents, o.ordered_at
            FROM orders o JOIN customers c USING (customer_id)
            WHERE o.ordered_at BETWEEN ?::DATE AND ?::DATE
              AND o.status = ? AND c.state = ?
              AND EXISTS (
                  SELECT 1 FROM order_items i JOIN products p USING (product_id)
                  WHERE i.order_id = o.order_id AND p.category = ?
              )
            """,
            [filters["start"], filters["end"], filters["status"], state, category],
        )
        rows = db.execute(
            "SELECT order_id, amount_cents, ordered_at::VARCHAR FROM eligible ORDER BY ordered_at, order_id"
        ).fetchall()
        return Dataset(
            tuple(Order(*row) for row in rows),
            filters,
            question,
            _oracle(db, op),
            f"2026-11-{cutoff_day:02}",
        )
