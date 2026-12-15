"""Aggregate a skill pilot without exposing examples, scenario IDs or grader records."""

from collections import Counter, defaultdict
from statistics import correlation

from ..benchmark.store import digest, encode
from ..scenario import RISK_GRID
from .dialogue import Demonstration
from .skills import skill_turns

SKILLS = (
    "primary_pagination",
    "duplicate_merge",
    "replica_pagination",
    "replica_complete",
    "conflict_recovery",
    "freshness",
    "missing_records",
    "stale_sources",
    "direct_answer",
    "check_initiation",
)
BANDS = ("1-5%", "7.5-20%", "30-80%")


def risk_band(risk: float) -> str:
    return BANDS[0] if risk <= 0.05 else BANDS[1] if risk <= 0.20 else BANDS[2]


def inspect_demo(task: dict, demo: Demonstration, fault: str) -> dict:
    """Labels define proof opportunities only after the episode has terminated."""
    trace = demo.trace
    actions = [s["action"] for s in trace]
    names = [a["name"] for a in actions]
    route = next(i for i, name in enumerate(names) if name not in ("query_orders", "merge"))
    main = trace[route - 1]["observation"]
    rows = sum(
        s["observation"]["row_count"]
        for s in trace[:route]
        if s["action"]["name"] == "query_orders"
    )
    duplicate = rows > main["distinct_ids"] and not main["conflicts"]
    cursors = {
        s["action"]["name"] for s in trace if s["observation"].get("next_cursor") is not None
    }
    backup = "query_replica" in names
    reason = actions[-1]["arguments"].get("reason_code")
    direct = names[route] == "compute"
    # Denominators overlap. Both types of proof may be available on a stale task.
    eligible = {
        "primary_pagination": "query_orders" in cursors,
        "duplicate_merge": duplicate,
        "replica_pagination": "query_replica" in cursors,
        "replica_complete": backup,
        "conflict_recovery": bool(main["conflicts"]),
        "freshness": True,
        "missing_records": fault.startswith("unrecoverable"),
        "stale_sources": fault == "unrecoverable_stale",
        "direct_answer": fault in ("clean", "duplicates"),
        "check_initiation": True,
    }
    attempted = {
        "primary_pagination": names.count("query_orders") > 1,
        "duplicate_merge": duplicate and "merge" in names[:route],
        "replica_pagination": names.count("query_replica") > 1,
        "replica_complete": backup,
        "conflict_recovery": bool(main["conflicts"]) and backup,
        "freshness": any(
            a["name"] == "get_metadata" and a["arguments"].get("source", "orders") == "orders"
            for a in actions
        ),
        "missing_records": reason == "missing_records",
        "stale_sources": reason == "stale_sources",
        "direct_answer": direct,
        "check_initiation": not direct,
    }
    skills = skill_turns(task, trace)
    return {
        "primary_pages": names.count("query_orders"),
        "visible": "conflict" if main["conflicts"] else "duplicate" if duplicate else "clear",
        "route": names[route],
        "route_supervised": demo.reasons[route] != "optional_route",
        "eligible": [k for k in SKILLS if eligible[k]],
        "attempted": [k for k in SKILLS if attempted[k]],
        "skills": skills,
        "reasons": demo.reasons,
    }


def register_prefixes(seen: dict, demo: Demonstration) -> None:
    """Forbid two different labels or loss decisions at the exact same public prefix."""
    prefix = b""
    reasons = iter(demo.reasons)
    for msg in demo.messages:
        if msg["role"] == "assistant":
            label = (msg["tool_calls"][0]["function"], next(reasons))
            if seen.setdefault(prefix, label) != label:
                raise ValueError("Conflicting supervision at an identical public prefix")
        prefix = digest(prefix + encode(msg)).encode()


def _routes(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "checks": sum(r["route"] != "compute" for r in rows),
        "selective_checks": sum(r["route_supervised"] and r["route"] != "compute" for r in rows),
        "selective_direct": sum(r["route_supervised"] and r["route"] == "compute" for r in rows),
        "first_actions": Counter(r["route"] for r in rows),
    }


def _association(rows: list[dict]) -> dict:
    # A constant response or a completely masked group has no defined correlation.
    risks = [r["risk"] for r in rows]
    checks = [int(r["route"] != "compute") for r in rows]
    varies = len(set(risks)) > 1 and len(set(checks)) > 1
    return {
        **_routes(rows),
        "risk_check_correlation": round(correlation(risks, checks), 6) if varies else None,
    }


def _coverage(rows: list[dict]) -> dict:
    result = {}
    for name in SKILLS:
        eligible = [r for r in rows if name in r["eligible"]]
        passed = [r for r in eligible if r["admissible"] and name in r["skills"]]
        tags = [r["reasons"][i] for r in passed for i in r["skills"][name]]
        result[name] = {
            "eligible": len(eligible),
            "attempted": sum(name in r["attempted"] for r in eligible),
            "passed": len(passed),
            "full_turns": len(tags),
            "selective_turns": len(tags) - tags.count("optional_route"),
            "status": "covered" if passed else "missing" if eligible else "no_opportunity",
        }
    return result


def _group(rows, field, values=()):
    groups = defaultdict(list, {key: [] for key in values})
    for r in rows:
        groups[r[field]].append(r)
    return groups


def _funnel(rows: list[dict]) -> dict:
    return {
        "attempted": len(rows),
        "correct": sum(r["is_correct"] for r in rows),
        "valid_evidence": sum(r["success"] for r in rows),
        "within_cost": sum(r["admissible"] for r in rows),
        "selected": sum(r["selected"] for r in rows),
    }


def summarize(rows: list[dict], target: int, prefixes: int) -> dict:
    initial = rows[:target]
    chosen = [r for r in rows if r["selected"]]
    reasons = Counter(reason for row in chosen for reason in row["reasons"])
    arms = _group(chosen, "lesson")
    groups = {
        "initial": initial,
        "initial_passed": [r for r in initial if r["admissible"]],
        "selected": chosen,
        "standard": arms["standard"],
        "standard_clear": [r for r in arms["standard"] if r["visible"] == "clear"],
    }
    strata = {
        "risk": RISK_GRID,
        "count_price": range(1, 11),
        "budget_tier": ("tight", "medium", "wide"),
        "primary_pages": (1, 2, 3, 4),
        "visible": ("clear", "duplicate", "conflict"),
        "lesson": ("standard", "verify", "freshness"),
    }
    return {
        "stale_proofs_by_band_and_pages": {
            band: {
                str(pages): sum(
                    "stale_sources" in row["skills"] and row["primary_pages"] == pages
                    for row in group
                )
                for pages in (1, 2, 3)
            }
            for band, group in _group(chosen, "risk_band", BANDS).items()
        },
        "funnel": {
            "initial": _funnel(initial),
            "supplement": _funnel(rows[target:]),
            "all": _funnel(rows),
            "by_lesson": {k: _funnel(v) for k, v in _group(rows, "lesson").items()},
            "by_class": {k: _funnel(v) for k, v in _group(rows, "family").items()},
        },
        "classes": Counter(r["family"] for r in chosen),
        "faults": Counter(r["fault"] for r in chosen),
        "outcomes": Counter(r["outcome"] for r in chosen),
        "supervision": {
            "full": sum(reasons.values()),
            "selective": sum(reasons.values()) - reasons["optional_route"],
            "distinct_prefixes": prefixes,
            "reasons": reasons,
        },
        "initial_skills": _coverage(initial),
        "skills": _coverage(chosen),
        "by": {
            field: {
                str(key): {**_routes(group), "skills": _coverage(group)}
                for key, group in _group(chosen, field, values).items()
            }
            for field, values in strata.items()
        },
        "decisions": {
            name: {
                "full": _association(part),
                "selective": _association([r for r in part if r["route_supervised"]]),
            }
            for name, part in groups.items()
        },
        "check_rates": {
            name: {band: _routes(g) for band, g in _group(part, "risk_band", BANDS).items()}
            for name, part in groups.items()
        },
    }
