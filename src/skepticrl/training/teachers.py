"""Train-only rule demonstrations driven exclusively by public tool observations."""

from collections.abc import Generator

from ..agents.schemas import validate_action
from ..policies import _action, _plan, _read_pages

TEACHERS = ("direct", "adaptive_plus", "verify", "freshness")


def _answer(op: str, rows: dict) -> Generator[dict, dict, None]:
    result = yield _action(
        "compute",
        op=op,
        handle=rows["handle"],
        field="order_id" if op == "count" else "amount_cents",
    )
    yield _action("submit_answer", value=result["value"], evidence_handle=result["handle"])


def _freshness(task: dict) -> Generator[dict, dict, None]:
    """Choose the proof from observed timestamps or counts, never from a fault label."""
    filters = task["filters"]
    blocked = _action("abstain", reason_code="insufficient_budget", evidence_handles=[])
    primary, _ = yield from _read_pages("query_orders", filters)
    if primary is None:
        yield blocked
        return

    stamp = count = None
    if not primary["conflicts"]:
        stamp = yield _action("get_metadata", source="orders")
        if "as_of" not in stamp:
            yield blocked
            return
        # A current snapshot can still be incomplete. For an expired snapshot,
        # save the count fee to fund the second timestamp even on a tight budget.
        if stamp["as_of"] >= filters["end"]:
            count = yield _action("count_orders", filters=filters)
            if "count" not in count:
                yield blocked
                return
            if count["count"] == primary["distinct_ids"]:
                yield from _answer(task["op"], primary)
                return

    replica, _ = yield from _read_pages("query_replica", filters)
    if replica is None:
        yield blocked
        return
    if count is not None:
        if replica["distinct_ids"] < count["count"]:
            yield _action(
                "abstain",
                reason_code="missing_records",
                evidence_handles=[primary["handle"], count["handle"], replica["handle"]],
            )
            return
    elif stamp is not None:
        backup_stamp = yield _action("get_metadata", source="replica")
        if "as_of" not in backup_stamp:
            yield blocked
            return
        if backup_stamp["as_of"] < filters["end"]:
            yield _action(
                "abstain",
                reason_code="stale_sources",
                evidence_handles=[
                    primary["handle"],
                    stamp["handle"],
                    replica["handle"],
                    backup_stamp["handle"],
                ],
            )
            return

    # A primary amount conflict survives merging. Keep the backup lineage separate.
    yield from _answer(task["op"], replica)


def teacher_actions(task: dict, teacher: str) -> Generator[dict, dict, None]:
    """Start with next(), then send each nonterminal observation back into the rule."""
    if teacher not in TEACHERS:
        raise ValueError(f"Unknown teacher: {teacher}")
    plan = _freshness(task) if teacher == "freshness" else _plan(task, teacher)
    action = next(plan)
    while True:
        args = action["arguments"]
        if "cursor" in args and args["cursor"] is None:
            del args["cursor"]
        validate_action(action, task["op"], tool_version="clarified")
        observation = yield action
        if action["name"] in ("abstain", "submit_answer"):
            return
        action = plan.send(observation)
