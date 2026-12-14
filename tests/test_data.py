"""The SQL oracle must agree with the public arithmetic tool on complete data."""

import pytest

from skepticrl.data import Order, compute, generate
from skepticrl.scenario import Settings, build

OPS = ("sum", "count", "avg", "top_k", "growth")


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize(
    ("seed", "visible", "missing"), [(0, 100, 0), (4, 210, 57), (5831, 300, 100)]
)
def test_matching_rows_and_oracle(seed, visible, missing, op):
    task = generate(seed, visible, missing, op)
    rows = task.rows
    assert len(rows) == visible + missing
    assert len({r.order_id for r in rows}) == len(rows)
    assert all(r.order_id.startswith("O") for r in rows)  # excluded state/date/category/status
    assert sorted(rows, key=lambda r: (r.ordered_at, r.order_id)) == list(rows)
    assert all(task.filters["start"] <= r.ordered_at <= task.cutoff for r in rows[:visible])
    assert all(task.cutoff < r.ordered_at <= task.filters["end"] for r in rows[visible:])
    assert task.answer == compute(rows, op)


def test_visible_prefix_is_reproducible_and_not_affected_by_unobserved_records():
    clean = generate(340, 100, 0, "sum")
    other = generate(340, 100, 300, "sum")
    assert clean == generate(340, 100, 0, "sum")
    assert clean.rows == other.rows[:100]
    assert clean.rows != generate(341, 100, 0, "sum").rows
    assert clean.filters == other.filters
    assert clean.question == other.question
    assert clean.answer < other.answer


def test_cutoff_varies_and_clean_orders_can_reach_late_november():
    tasks = [generate(seed, 100, 0, "sum") for seed in range(12)]
    assert len({task.cutoff for task in tasks}) > 1
    assert any(task.rows[-1].ordered_at > "2026-11-24" for task in tasks)


@pytest.mark.parametrize("seed", [0, 3, 4, 6, 11])
def test_entire_primary_calendar_is_matched_and_stale_metadata_is_truthful(seed):
    clean = build(Settings(seed=seed, fault="clean"))
    for fault in ("truncation", "unrecoverable", "stale", "unrecoverable_stale", "sample"):
        world = build(Settings(seed=seed, fault=fault, failure_rate=0.5))
        assert world.orders == clean.orders
        assert world.task.cutoff == clean.task.cutoff
        stale = world.fault in ("stale", "unrecoverable_stale")
        end = world.task.filters["end"]
        assert world.as_of("orders") == (world.task.cutoff if stale else end)
        replica_stale = world.fault == "unrecoverable_stale"
        assert world.as_of("replica") == (world.task.cutoff if replica_stale else end)
        for source, rows in (("orders", world.orders), ("replica", world.replica)):
            assert all(row.ordered_at <= world.as_of(source) for row in rows)
            if world.as_of(source) < end:
                assert rows == tuple(
                    row for row in world.task.rows if row.ordered_at <= world.as_of(source)
                )
                assert len(rows) < len(world.task.rows)


def test_aggregates_round_half_up_and_keep_duplicates():
    first = Order("A", 20_000, "2026-11-15")
    last = Order("B", 19_999, "2026-11-16")
    assert compute([first, last], "avg") == 20_000
    assert compute([first, last], "growth") == -1  # -0.5 basis points
    assert compute([first, last, last], "count") == 3
    assert compute([first, last, last], "sum") == 59_998


def test_rank_has_stable_ties():
    rows = [Order(oid, 250, "2026-11-04") for oid in "BCFEAD"]
    assert compute(rows, "top_k") == list("ABCDE")


def test_invalid_input():
    with pytest.raises(ValueError):
        generate(0, 400, 1, "sum")
    with pytest.raises(ValueError):
        generate(0, 100, 20, "other")
    with pytest.raises(ValueError):
        compute([Order("A", 1, "2026-11-16")], "growth")
    with pytest.raises(ValueError):
        compute([], "avg")
