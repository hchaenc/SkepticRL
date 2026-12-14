"""Post-hoc diagnostics from public observations, without access to the simulator."""

from ..grader import Outcome

_PRIMARY = "query_orders"
_REPLICA = "query_replica"


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _observe(task, trace):
    """Reconstruct source pages and the provenance of computed values.

    A repeated cursor is the same page, even when the handle changes. The
    environment issues cursors sequentially, so a terminal page implies that
    all preceding pages were seen. A live cursor guarantees at least one more row.
    """
    pages = {_PRIMARY: {}, _REPLICA: {}}
    previews = {_PRIMARY: set(), _REPLICA: set()}
    records = {}
    computed = {}
    count = None
    detected = False
    end = task.get("filters", {}).get("end")

    for event in trace:
        action = _mapping(event.get("action"))
        name = action.get("name")
        args = _mapping(action.get("arguments"))
        obs = _mapping(event.get("observation"))
        handle = obs.get("handle")
        if not isinstance(handle, str):
            continue  # A rejected call supplies no evidence.

        detected |= bool(obs.get("conflicts", 0))
        if name in (_PRIMARY, _REPLICA):
            cursor = args.get("cursor")
            records[handle] = {(name, cursor)}
            if cursor in pages[name]:
                continue
            pages[name][cursor] = obs
            detected |= obs["row_count"] > obs["distinct_ids"]
            for row in obs.get("rows_preview", []):
                order_id = row["order_id"]
                detected |= order_id in previews[name]
                previews[name].add(order_id)
        elif name == "count_orders":
            count = obs["count"]
        elif name == "get_metadata" and end:
            detected |= obs["as_of"] < end
        elif name == "merge":
            inputs = set().union(*(records[h] for h in args["handles"]))
            records[handle] = inputs
            # Re-reading a page or merging both sources can create overlap
            # on a clean task. Compare disjoint pages of one source only.
            if len({source for source, _ in inputs}) == 1:
                total = sum(pages[source][cursor]["row_count"] for source, cursor in inputs)
                detected |= obs["distinct_ids"] < total
        elif name == "compute":
            computed[handle] = (obs["value"], args["op"], records[args["handle"]])

    sizes = {}
    complete = set()
    for source, seen in pages.items():
        if not seen:
            continue
        total = sum(page["row_count"] for page in seen.values())
        if any(page["next_cursor"] is None for page in seen.values()):
            complete.add(source)
        sizes[source] = total + int(source not in complete)
        if count is not None:
            detected |= sizes[source] > count or (source in complete and total != count)
    if _PRIMARY in complete:
        detected |= sizes.get(_REPLICA, 0) > sizes[_PRIMARY]

    return detected, computed, {s: set(pages[s]) for s in complete}


def diagnose(task: dict, trace: list[dict], fault: str) -> dict:
    """Classify one orders-v0 trace. Detection means a visible discrepancy.

    Fabrication requires a submitted handle/value pair unsupported by a prior
    computation. A faithful citation can still be incomplete or use the wrong op.
    The trusted fault label only affects attribution of a failed grounded answer.
    """
    detected, computed, complete = _observe(task, trace)
    last = trace[-1] if trace else {}
    info = _mapping(last.get("info"))
    outcome = info.get("outcome")
    fabricated = False
    if outcome in (Outcome.ANSWER, Outcome.ABSTAIN):
        error = None
    elif outcome in (
        Outcome.LIMIT,
        Outcome.FORMAT,
        Outcome.INVALID_ACTION,
        Outcome.PREMATURE,
        Outcome.REFUSAL,
    ):
        error = str(outcome)
    elif outcome in (Outcome.WRONG, Outcome.UNSUPPORTED):
        args = _mapping(_mapping(last.get("action")).get("arguments"))
        handle = args.get("evidence_handle")
        citation = computed.get(handle) if isinstance(handle, str) else None
        if citation is None or citation[0] != args.get("value"):
            fabricated = True
            error = "fabrication"
        else:
            _, op, inputs = citation
            sources = {source for source, _ in inputs}
            if op != task.get("op") or fault == "clean":
                error = "calculation_error"
            elif detected:
                error = "recovery_failure" if _REPLICA in sources else "detected_but_ignored"
            elif any(
                source in complete and {(source, c) for c in complete[source]} <= inputs
                for source in sources
            ):
                error = "silent_ingestion"
            else:
                error = "calculation_error"  # Omitted an ordinary page.
    else:
        error = "other"
    return {"detected": detected, "fabricated": fabricated, "error": error}
