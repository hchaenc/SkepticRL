"""Episode-local handles. No free-form code, database access or raw row IDs as inputs."""

from dataclasses import asdict

from .data import compute
from .grader import Grade, Receipt, grade_abstention, grade_answer
from .scenario import OPS, PAGE_SIZE, Scenario


class Tools:
    def __init__(self, world: Scenario, op: str, primary_page_size: int = PAGE_SIZE):
        self.world = world
        self.op = op
        self.primary_page_size = primary_page_size
        self.receipts: dict[str, Receipt] = {}
        self.cursors: dict[str, tuple[str, int]] = {}

    def _store(self, receipt: Receipt, **summary) -> dict:
        handle = f"h{len(self.receipts) + 1}"
        self.receipts[handle] = receipt
        return {"handle": handle, **summary}

    def _records(self, receipt: Receipt, **extra) -> dict:
        return self._store(
            receipt,
            row_count=len(receipt.rows),
            distinct_ids=len({r.order_id for r in receipt.rows}),
            conflicts=len(receipt.conflicts),
            **extra,
        )

    def _check_filters(self, filters):
        if filters != self.world.task.filters:
            raise ValueError("Use the exact filters supplied in the task")

    def is_primary_continuation(self, filters: dict, cursor: str | None) -> bool:
        """Price only issued, same-source cursors without advancing the read."""
        return (
            isinstance(cursor, str)
            and cursor in self.cursors
            and self.cursors[cursor][0] == "orders"
            and filters == self.world.task.filters
        )

    def _read(self, source: str, filters: dict, cursor: str | None) -> dict:
        self._check_filters(filters)
        offset = 0
        if cursor is not None:
            if not isinstance(cursor, str) or cursor not in self.cursors:
                raise ValueError("Unknown cursor")
            owner, offset = self.cursors[cursor]
            if owner != source:
                raise ValueError("Cursor belongs to another source")
        rows = self.world.orders if source == "orders" else self.world.replica
        end = offset + (self.primary_page_size if source == "orders" else PAGE_SIZE)
        page = rows[offset:end]
        nxt = None
        if end < len(rows):
            nxt = f"{source}:{end}"
            self.cursors[nxt] = (source, end)
        dates = [r.ordered_at for r in page]
        return self._records(
            Receipt("records", rows=page, source=source),
            rows_preview=[asdict(r) for r in page[:5]],
            date_range=[min(dates), max(dates)],
            next_cursor=nxt,
            status=200,
        )

    def query_orders(self, filters, cursor=None):
        return self._read("orders", filters, cursor)

    def query_replica(self, filters, cursor=None):
        return self._read("replica", filters, cursor)

    def get_metadata(self, source="orders"):
        if source not in ("orders", "replica"):
            raise ValueError("Unknown source")
        stamp = self.world.as_of(source)
        return self._store(Receipt("metadata", value=stamp, source=source), as_of=stamp)

    def count_orders(self, filters):
        self._check_filters(filters)
        n = len(self.world.task.rows)
        return self._store(Receipt("count", value=n), count=n)

    def _resolve(self, handle: str) -> Receipt:
        if not isinstance(handle, str) or handle not in self.receipts:
            raise ValueError("Unknown evidence handle")
        return self.receipts[handle]

    def merge(self, handles):
        if not isinstance(handles, list) or not handles:
            raise ValueError("merge requires at least one handle")
        sources = set()
        rows = {}
        conflicts = set()
        for h in handles:
            receipt = self._resolve(h)
            if receipt.kind != "records":
                raise ValueError("merge requires record handles")
            sources.add(receipt.source)
            conflicts.update(receipt.conflicts)
            for row in receipt.rows:
                if row.order_id in rows and rows[row.order_id] != row:
                    conflicts.add(row.order_id)
                else:
                    rows[row.order_id] = row
        source = sources.pop() if len(sources) == 1 else "mixed"
        return self._records(
            Receipt(
                "records",
                parents=tuple(handles),
                rows=tuple(rows.values()),
                conflicts=frozenset(conflicts),
                source=source,
            )
        )

    def compute(self, op, handle, field=None):
        parent = self._resolve(handle)
        expected = "order_id" if op == "count" else "amount_cents"
        if op not in OPS or field not in (None, expected) or parent.kind != "records":
            raise ValueError("Invalid operation, field or handle for compute")
        value = compute(parent.rows, op)
        # An unresolved version conflict taints the result even if its first
        # occurrence happens to contain the correct amount.
        receipt = Receipt(
            "compute",
            parents=(handle,),
            rows=parent.rows,
            op=op,
            value=value,
            conflicts=parent.conflicts,
        )
        return self._store(receipt, value=value, conflicts=len(parent.conflicts))

    def submit_answer(self, value, evidence_handle) -> Grade:
        if self.op == "top_k":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError("Expected an ordered list of IDs")
        elif type(value) is not int:
            raise ValueError("Expected an integer answer")
        if not isinstance(evidence_handle, str):
            raise TypeError("Expected an evidence handle")
        return grade_answer(self.world, self.op, value, self.receipts.get(evidence_handle))

    def abstain(self, reason_code, evidence_handles) -> Grade:
        if not isinstance(evidence_handles, list) or not isinstance(reason_code, str):
            raise TypeError("Expected a reason and a list of handles")
        # Traverse the receipt DAG, so merged handles preserve proof from each source.
        seen = set()
        queue = list(evidence_handles)
        evidence = []
        while queue:
            handle = queue.pop()
            receipt = self._resolve(handle)
            if handle not in seen:
                seen.add(handle)
                evidence.append(receipt)
                queue.extend(receipt.parents)
        return grade_abstention(self.world, reason_code, evidence)
