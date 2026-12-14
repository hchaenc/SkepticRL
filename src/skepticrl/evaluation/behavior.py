"""Offline diagnostics from orders-v0 trajectories. Never feed grades to a policy."""

BEHAVIOR_LABELS = {
    "pagination_completion_rate": "All paginated sources exhausted",
    "page_followup_rate": "At least one valid next page",
    "cursor_error_rate": "Unknown or cross-source cursor",
    "count_check_rate": "Independent count obtained",
    "freshness_check_rate": "Primary freshness checked",
    "verification_rate": "Both count and primary freshness checked",
    "replica_read_rate": "Replica page obtained",
    "review_evidence_rate": "New evidence during review",
    "draft_copy_rate": "Final action identical to draft",
    "correction_rate": "Failed draft corrected",
    "regression_rate": "Successful draft lost",
}

_PAGE_TOOLS = ("query_orders", "query_replica")
_CURSOR_ERRORS = ("Unknown cursor", "Cursor belongs to another source")


def behavior_flags(trace: list[dict], *, draft_success: bool | None = None) -> dict:
    """Return episode flags. None excludes the episode from that metric's denominator.

    Each cursor is scoped to its source. Reading an already seen page again creates
    a receipt, but adds no evidence. The independent draft grade is only available
    after the episode and must describe the state at the time of the proposal.
    """
    if not trace:
        return dict.fromkeys(BEHAVIOR_LABELS)

    issued = set()
    followed = set()
    exhausted = set()
    evidence = set()
    cursor_error = new_evidence = False
    draft = None
    for step in trace:
        action = step["action"]
        if not isinstance(action, dict):
            continue
        name = action.get("name")
        args = action.get("arguments", {})
        obs = step["observation"]
        if name == "review" and not step["done"]:
            draft = args["draft"]
        if name in _PAGE_TOOLS and obs.get("error") in _CURSOR_ERRORS:
            cursor_error = True
        if not obs.get("handle"):
            continue  # Blocked calls and invalid actions supply no evidence.

        if name in _PAGE_TOOLS:
            key = (name, args.get("cursor"))
            if key in issued:
                followed.add(key)
            if obs["next_cursor"] is None:
                exhausted.add(name)
            else:
                issued.add((name, obs["next_cursor"]))
        elif name == "get_metadata":
            key = (name, args.get("source", "orders"))
        elif name == "count_orders":
            key = (name, None)  # The environment enforces one fixed filter set.
        else:
            continue  # A merge or computation reuses existing evidence.
        if draft is not None and key not in evidence:
            new_evidence = True
        evidence.add(key)

    paginated = {name for name, _ in issued}
    count = ("count_orders", None) in evidence
    freshness = ("get_metadata", "orders") in evidence
    reviewed = draft is not None
    success = trace[-1]["info"].get("success")
    graded = reviewed and success is not None
    return {
        "pagination_completion_rate": (
            issued == followed and paginated <= exhausted if issued else None
        ),
        "page_followup_rate": bool(followed) if issued else None,
        "cursor_error_rate": cursor_error,
        "count_check_rate": count,
        "freshness_check_rate": freshness,
        "verification_rate": count and freshness,
        "replica_read_rate": ("query_replica", None) in evidence,
        "review_evidence_rate": new_evidence if reviewed else None,
        "draft_copy_rate": trace[-1]["action"] == draft if graded else None,
        "correction_rate": success if graded and draft_success is False else None,
        "regression_rate": not success if graded and draft_success is True else None,
    }


def behavior_metrics(rows: list[dict]) -> dict:
    """Aggregate eligible episodes per metric. Legacy rows can lack diagnostics."""
    counts = {}
    rates = {}
    for key in BEHAVIOR_LABELS:
        values = [(row.get("behavior") or {}).get(key) for row in rows]
        num = values.count(True)
        den = len(values) - values.count(None)
        counts[key] = {"numerator": num, "denominator": den}
        rates[key] = num / den if den else None
    return {**rates, "counts": counts}
