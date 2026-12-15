"""Offline skill retention on replayed orders-v0 episodes, including failures."""

from ..grader import Outcome
from .behavior import BEHAVIOR_LABELS
from .metrics import _UNAVAILABLE, _ratio

_RECEIPTS = ("count_check_rate", "freshness_check_rate", "replica_read_rate")
_SOURCES = {"query_orders": "unfinished_primary_rate", "query_replica": "unfinished_replica_rate"}

SKILL_LABELS = {
    "cursor_error_rate": "Cursor error / all episodes",
    "eligible_cursor_error_rate": "Cursor error / episodes issued a cursor",
    "pagination_completion_rate": BEHAVIOR_LABELS["pagination_completion_rate"],
    "unfinished_source_rate": "Unfinished sources / paginated sources",
    "unfinished_primary_rate": "Unfinished primary / paginated primaries",
    "unfinished_replica_rate": "Unfinished replica / paginated replicas",
    "conflict_recovery_rate": "Valid answer / conflict tasks",
    "extra_evidence_attempt_rate": "Attempted a count, primary timestamp or replica read",
    "extra_evidence_rate": "Obtained any of the three receipts",
    **{k: BEHAVIOR_LABELS[k] for k in (*_RECEIPTS, "verification_rate")},
    "stale_freshness_check_rate": "Primary freshness checked / stale primaries",
    "missing_records_recall": "Valid refusal / count-proof opportunities",
    "stale_sources_recall": "Valid refusal / timestamp-proof opportunities",
    "missing_records_proof_rate": "Valid count proof / count-proof opportunities",
    "stale_sources_proof_rate": "Valid timestamp proof / timestamp-proof opportunities",
    "false_refusal_rate": "Any refusal / answerable tasks",
    "clean_success_rate": "Valid answer / clean tasks",
    "direct_clean_success_rate": "Valid direct answer / clean tasks",
}


def skill_flags(trace: list[dict]) -> dict:
    """Extract additional diagnostics from a verified terminal trace."""
    if not trace or not trace[-1]["done"]:
        raise ValueError("Expected a complete episode")
    paginated, exhausted = set(), set()
    attempted = False
    for step in trace:
        action, obs = step["action"], step["observation"]
        name = action["name"]
        if name in ("count_orders", "query_replica") or (
            name == "get_metadata" and action["arguments"].get("source", "orders") == "orders"
        ):
            attempted = True
        if name in _SOURCES and obs.get("handle"):
            # Cursors are issued sequentially. Reopening a page cannot undo exhaustion.
            if obs["next_cursor"] is None:
                exhausted.add(name)
            else:
                paginated.add(name)

    last = trace[-1]
    proof = None
    if last["info"]["outcome"] == Outcome.ABSTAIN:
        proof = last["action"]["arguments"]["reason_code"]
    return {
        "extra_evidence_attempt_rate": attempted,
        "proof": proof,
        "any_check": any(
            step["action"]["name"] in ("query_replica", "count_orders", "get_metadata")
            for step in trace
        ),
        **{k: name not in exhausted if name in paginated else None for name, k in _SOURCES.items()},
    }


def _episode_flags(row: dict) -> dict:
    behavior, skills = row["behavior"], row["skills"]
    fault = row["fault"]
    clean = fault == "clean"
    stale = fault in ("stale", "unrecoverable_stale")
    # A stale unavailable snapshot also lacks rows, so both proofs are possible.
    count_proof = fault in _UNAVAILABLE
    stale_proof = fault == "unrecoverable_stale"
    answered = row["outcome"] == Outcome.ANSWER
    refused = row["outcome"] == Outcome.ABSTAIN
    direct = row["first_move"] == "compute" and not skills["any_check"]
    paginated = behavior["pagination_completion_rate"] is not None
    return {
        **behavior,
        **skills,
        "eligible_cursor_error_rate": behavior["cursor_error_rate"] if paginated else None,
        "conflict_recovery_rate": answered if fault == "conflict" else None,
        "extra_evidence_rate": any(behavior[k] for k in _RECEIPTS),
        "stale_freshness_check_rate": behavior["freshness_check_rate"] if stale else None,
        "missing_records_recall": refused if count_proof else None,
        "stale_sources_recall": refused if stale_proof else None,
        "missing_records_proof_rate": skills["proof"] == "missing_records" if count_proof else None,
        "stale_sources_proof_rate": skills["proof"] == "stale_sources" if stale_proof else None,
        "false_refusal_rate": row["abstained"] if not count_proof else None,
        "clean_success_rate": answered if clean else None,
        "direct_clean_success_rate": answered and direct if clean else None,
    }


def skill_metrics(rows: list[dict]) -> dict:
    """Count eligible episodes, pooling unfinished reads by episode and source."""
    episodes = [_episode_flags(row) for row in rows]
    rates, counts = {}, {}
    for key in SKILL_LABELS:
        keys = _SOURCES.values() if key == "unfinished_source_rate" else (key,)
        values = [episode[k] for episode in episodes for k in keys]
        num = values.count(True)
        den = len(values) - values.count(None)
        rates[key] = _ratio(num, den)
        counts[key] = {"numerator": num, "denominator": den}
    return {**rates, "counts": counts}
