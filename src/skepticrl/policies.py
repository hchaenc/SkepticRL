"""Executable rules for orders-v0. Policies only see reset/step observations."""

from collections.abc import Generator
from typing import Protocol

from .scenario import PAGE_SIZE

POLICIES = ("direct", "verify", "adaptive", "replica_first", "adaptive_plus")


class ToolEnv(Protocol):
    def reset(self) -> dict: ...
    def step(self, action: dict) -> dict: ...


def _action(name: str, **kwargs) -> dict:
    return {"name": name, "arguments": kwargs}


def _read_pages(source: str, filters: dict) -> Generator[dict, dict, tuple[dict | None, int]]:
    """Return complete evidence only. A partial result still has a page count."""
    handles = []
    cursor = None
    while True:
        page = yield _action(source, filters=filters, cursor=cursor)
        if page.get("error") == "insufficient_budget":
            return None, len(handles)
        handles.append(page["handle"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    if len(handles) > 1 or page["row_count"] != page["distinct_ids"]:
        page = yield _action("merge", handles=handles)
    return page, len(handles)


def _adaptive_route(task: dict, pages: int, distinct_ids: int, *, plus: bool) -> str:
    """Compare plans on the public prior.

    The original rule prices one extra page per repair. The stronger rule
    uses spare capacity in the last page and a uniform 1..100 gap prior.
    Neither rule observes the actual number of missing rows.
    """
    risk = task["failure_rate"]
    repaired = risk * task["recoverability"]
    missing = risk - repaired
    budget = task["budget"]
    fee = task["penalty"] / budget
    costs = task["costs"]
    main = pages * costs["query_orders"]
    count = costs["count_orders"]
    extra = costs["query_replica"]
    replica = pages * extra

    plans = {"direct": ((1 - risk) * (1 - fee * main) - risk, main)}
    base = main + count + replica
    if base > budget:
        return "direct"
    if not plus:
        cost = main + count + risk * replica + repaired * extra
        plans["count"] = (1 - 0.3 * missing - fee * cost, cost)
    else:
        spare = pages * PAGE_SIZE - distinct_ids
        overflow = max(0, PAGE_SIZE - spare) / PAGE_SIZE
        # Per plan, price clean, irrecoverable and repaired outcomes separately.
        # With a full page, exclude plans that cannot fund the E0 repair branch.
        for route, clean_cost, repair_cost in (
            ("count", main + count, base),
            ("replica_first", base, main + replica),
        ):
            fits = repair_cost + extra <= budget
            if not fits and overflow == 1:
                continue
            # If the next page is blocked, the rule abstains on a recoverable
            # case (-0.3). Its actual spend still counts, without a reward fee.
            blocked = 0 if fits else repaired * overflow
            cost = (1 - risk) * clean_cost + missing * base + repaired * repair_cost
            if fits:
                cost += repaired * overflow * extra
            reward = 1 - 0.3 * missing - 1.3 * blocked - fee * (cost - blocked * repair_cost)
            plans[route] = (reward, cost)

    # Match E0's tie-break: cheaper, then direct, count, replica in that order.
    def rank(route):
        utility, cost = plans[route]
        return round(utility, 12), -round(cost, 12)

    return max(plans, key=rank)


def _plan(task: dict, name: str) -> Generator[dict, dict, None]:
    filters = task["filters"]
    rows, pages = yield from _read_pages("query_orders", filters)
    incomplete = _action("abstain", reason_code="insufficient_budget", evidence_handles=[])
    if rows is None:
        yield incomplete
        return

    conflicts = rows["conflicts"] > 0
    route = name
    if name in ("adaptive", "adaptive_plus"):
        if conflicts:
            route = "replica_first" if name == "adaptive_plus" else "count"
        else:
            route = _adaptive_route(task, pages, rows["distinct_ids"], plus=name == "adaptive_plus")

    count = None
    gap = False
    if route in ("verify", "count"):
        count = yield _action("count_orders", filters=filters)
        if "count" in count:
            gap = rows["distinct_ids"] != count["count"]
            if route == "verify":
                metadata = yield _action("get_metadata", source="orders")
                gap = gap or metadata.get("as_of", filters["end"]) < filters["end"]

    if route == "replica_first" or gap or (conflicts and route != "direct"):
        replica, read = yield from _read_pages("query_replica", filters)
        if replica is None:
            # A visible conflict, gap or unfinished cursor rules out a blind answer.
            if conflicts or gap or read:
                yield incomplete
                return
        else:
            if route == "replica_first" and replica["distinct_ids"] <= rows["distinct_ids"]:
                count = yield _action("count_orders", filters=filters)
            if count and "count" in count and replica["distinct_ids"] != count["count"]:
                yield _action(
                    "abstain",
                    reason_code="missing_records",
                    evidence_handles=[rows["handle"], count["handle"], replica["handle"]],
                )
                return
            if conflicts or gap or replica["distinct_ids"] > rows["distinct_ids"]:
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
    """Run a baseline through the public tool interface until the episode ends.

    Direct trusts the main result. Verify checks count and freshness. Replica
    first counts only if the replica adds no IDs. Adaptive chooses between
    direct and count-first, while adaptive_plus also considers replica-first.
    """
    if name not in POLICIES:
        raise ValueError(f"Unknown policy: {name}")
    plan = _plan(env.reset(), name)
    action = next(plan)
    while True:
        result = env.step(action)
        if result["done"]:
            return result
        action = plan.send(result["observation"])
