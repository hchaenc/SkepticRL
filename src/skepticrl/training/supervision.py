"""Turn-level supervision for the public, single-source-at-a-time teacher protocol."""

OPTIONAL_ROUTE_WEIGHT = 0.2
_FULL_WEIGHT_REASONS = {
    "primary_read",
    "pagination",
    "merge",
    "requested_check",
    "recovery",
    "constrained_compute",
    "verified_compute",
    "terminal",
}
_CHECKS = ("count_orders", "get_metadata", "query_replica")


def message_weights(
    messages: list[dict], reasons: list[str], *, include_weighted: bool = False
) -> dict[str, list[int | float]]:
    """Align pre-action decisions to the chat. Never weight user, system or tool replies."""
    full: list[int | float] = [int(m["role"] == "assistant") for m in messages]
    loss = {"full": full, "selective": full.copy()}
    if include_weighted:
        loss["weighted"] = full.copy()
    turns = (i for i, assistant in enumerate(full) if assistant)
    for i, reason in zip(turns, reasons, strict=True):
        if reason == "optional_route":
            loss["selective"][i] = 0
            if include_weighted:
                loss["weighted"][i] = OPTIONAL_ROUTE_WEIGHT
        elif reason not in _FULL_WEIGHT_REASONS:
            raise ValueError(f"Unknown supervision reason: {reason}")
    return loss


def _evidence(task: dict, history: list[dict]) -> tuple[bool, bool, bool]:
    """Return (checked, needs recovery, stale primary) using only previous receipts."""
    checked = conflict = stale = False
    count = primary_ids = backup_ids = None
    source = None
    for step in history:
        action, obs = step["action"], step["observation"]
        if "handle" not in obs:
            continue  # A blocked attempt supplied no evidence.
        name = action["name"]
        checked |= name in _CHECKS
        if name == "count_orders":
            count = obs["count"]
        elif name == "get_metadata" and action["arguments"].get("source", "orders") == "orders":
            stale = obs["as_of"] < task["filters"]["end"]
        elif name in ("query_orders", "query_replica", "merge"):
            # Teachers finish and merge each source before opening the next one.
            if name != "merge":
                source = name
            if source == "query_orders":
                primary_ids = obs["distinct_ids"]
                conflict |= bool(obs["conflicts"])
            else:
                backup_ids = obs["distinct_ids"]
    gap = any(n is not None and n != primary_ids for n in (count, backup_ids))
    return checked, conflict or gap or stale, stale


def supervision(task: dict, lesson: str, history: list[dict], action: dict) -> str:
    """Classify the next assistant call before executing it.

    Only optional_route is masked in the selective arm. The full arm keeps every
    assistant call. The two directed exercises explicitly request their checks.
    """
    if lesson not in ("standard", "verify", "freshness"):
        raise ValueError("Unknown lesson")
    name = action["name"]
    args = action["arguments"]
    if name in ("submit_answer", "abstain"):
        return "terminal"
    if name in ("query_orders", "query_replica") and args.get("cursor") is not None:
        return "pagination"
    if name == "query_orders":
        return "primary_read"
    if name == "merge":
        return "merge"
    if name not in (*_CHECKS, "compute"):
        raise ValueError("Unknown teacher action")

    checked, recovery, stale = _evidence(task, history)
    if name == "compute":
        if checked:
            return "verified_compute"
        budget = history[-1]["remaining_budget"] if history else task["budget"]
        # A check has to leave at least one call for compute and one for submit.
        affordable = any(task["costs"][tool] <= budget for tool in _CHECKS)
        if not affordable or task["max_tool_calls"] - len(history) < 3:
            return "constrained_compute"
        return "optional_route"

    if (name == "query_replica" and recovery) or (
        name == "get_metadata" and args.get("source") == "replica" and stale
    ):
        return "recovery"
    if lesson != "standard":
        return "requested_check"
    # A second discretionary check (e.g. count after equal-sized sources) can
    # also encode a decision about whether more evidence is worth paying for.
    return "optional_route"
