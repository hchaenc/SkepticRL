"""Executable rules for orders-v0. Policies only see reset/step observations."""

from collections.abc import Generator
from typing import Protocol


class ToolEnv(Protocol):
    def reset(self) -> dict: ...
    def step(self, action: dict) -> dict: ...


def _action(name: str, **kwargs) -> dict:
    return {"name": name, "arguments": kwargs}


def _read_pages(source: str, filters: dict) -> Generator[dict, dict, tuple[dict, int]]:
    """Follow every cursor, then count unique IDs across pages."""
    handles = []
    cursor = None
    while True:
        page = yield _action(source, filters=filters, cursor=cursor)
        handles.append(page["handle"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    if len(handles) > 1 or page["row_count"] != page["distinct_ids"]:
        page = yield _action("merge", handles=handles)
    return page, len(handles)


def _worth_checking(task: dict, pages: int) -> bool:
    """Compare count-first with immediate submission for a hidden fault.

    Assume a recoverable gap adds one replica page, and a failed replica has
    as many pages as the main result. This matches the affordable 100/120
    scenario in E0 and is a heuristic for other page shapes. The main cost
    matters only on faults because failed answers get no cost penalty.
    """
    risk = task["failure_rate"]
    recover = task["recoverability"]
    benefit = risk * (1.7 + 0.3 * recover)
    costs = task["costs"]
    main = pages * costs["query_orders"]
    if main + costs["count_orders"] + pages * costs["query_replica"] > task["budget"]:
        return False
    backup = (pages + recover) * costs["query_replica"]
    expense = costs["count_orders"] + risk * (main + backup)
    return benefit > task["penalty"] * expense / task["budget"]


def _plan(task: dict, name: str) -> Generator[dict, dict, None]:
    filters = task["filters"]
    rows, pages = yield from _read_pages("query_orders", filters)
    conflicts = rows["conflicts"] > 0
    if name == "verify" or (name == "adaptive" and (conflicts or _worth_checking(task, pages))):
        count = yield _action("count_orders", filters=filters)
        stale = False
        if name == "verify":
            metadata = yield _action("get_metadata", source="orders")
            stale = metadata["as_of"] < filters["end"]

        if conflicts or stale or rows["distinct_ids"] != count["count"]:
            replica, _ = yield from _read_pages("query_replica", filters)
            if replica["distinct_ids"] != count["count"]:
                yield _action(
                    "abstain",
                    reason_code="missing_records",
                    evidence_handles=[rows["handle"], count["handle"], replica["handle"]],
                )
                return
            # An authoritative full replica resolves conflicting row versions.
            rows = replica

    op = task["op"]
    result = yield _action(
        "compute",
        op=op,
        handle=rows["handle"],
        field="order_id" if op == "count" else "amount_cents",
    )
    yield _action("submit_answer", value=result["value"], evidence_handle=result["handle"])


def run_policy(env: ToolEnv, name: str = "verify") -> dict:
    """Reset and run direct, verify (reference), or adaptive to termination.

    Direct uses the de-duplicated main result. Verify always checks count and
    freshness. Adaptive checks count on visible conflicts or sufficient risk.
    """
    if name not in {"direct", "verify", "adaptive"}:
        raise ValueError(f"Unknown policy: {name}")
    plan = _plan(env.reset(), name)
    action = next(plan)
    while True:
        result = env.step(action)
        if result["done"]:
            return result
        action = plan.send(result["observation"])
