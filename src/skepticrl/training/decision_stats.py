"""Aggregate original and matched-risk first decisions without exporting any task IDs."""

from collections import Counter, defaultdict
from statistics import fmean

from ..agents.compact_plan import RISK_LEVELS
from ..agents.compact_risk import risk_summary
from ..evaluation.continuous_risk import TOOLS
from ..scenario import RISK_GRID
from .grpo_continuous import _stats


def _group(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def _cell(rows):
    teacher = Counter(r["teacher"] for r in rows)
    result = {
        "n": len(rows),
        "teacher_checked": len(rows) - teacher["compute"],
        "teacher_tools": dict(teacher),
    }
    if rows[0]["outcome"] is not None:
        actions = Counter(r["outcome"] for r in rows)
        # A failed call is neither a successful check nor a direct compute match.
        extra = sum(r["teacher"] == "compute" and r["outcome"] in TOOLS[1:] for r in rows)
        missed = sum(r["teacher"] != "compute" and r["outcome"] == "compute" for r in rows)
        result.update(
            checked=sum(actions[t] for t in TOOLS[1:]),
            tools=dict(actions),
            binary_match=len(rows) - extra - missed - actions["invalid"] - actions["other"],
            exact_match=sum(r["teacher"] == r["outcome"] for r in rows),
            extra=extra,
            missed=missed,
            invalid=actions["invalid"],
            other=actions["other"],
        )
    if rows[0]["scores"] is not None:
        for field in ("p_check", "log_odds", "mass"):
            result[f"mean_{field}"] = fmean(r["stats"][field] for r in rows)
        result["min_mass"] = min(r["stats"]["mass"] for r in rows)
    return result


def _summary(rows):
    return {
        "overall": _cell(rows),
        "by_risk": {
            str(risk): {
                "overall": _cell(group),
                "by_pages": {str(n): _cell(subset) for n, subset in _group(group, "pages").items()},
            }
            for risk, group in sorted(_group(rows, "risk").items())
        },
    }


def _contrast(rows):
    """Use the same endpoint receipt definition and paired bootstrap as Dev-349."""
    pairs = _group(rows, "task_id")
    if any({r["risk"] for r in group} != set(RISK_LEVELS) for group in pairs.values()):
        raise ValueError("Incomplete first-decision risk grid")
    low, high = RISK_LEVELS[0], RISK_LEVELS[-1]
    result = {"tasks": len(pairs)}
    for source in ("teacher", "outcome"):
        if rows[0][source] is None:
            continue
        data = risk_summary(
            [
                {
                    "task_id": r["task_id"],
                    "failure_rate": r["risk"],
                    "outcome": r[source],
                    "checked": r[source] in TOOLS[1:],
                }
                for r in rows
            ]
        )
        result[source] = {k: data[k] for k in ("high_minus_low", "high_only", "low_only", "ci95")}
    if rows[0]["scores"] is not None:
        levels = _group(rows, "risk")
        for field in ("p_check", "log_odds"):
            result[field] = fmean(r["stats"][field] for r in levels[high]) - fmean(
                r["stats"][field] for r in levels[low]
            )
    return result


def summarize(rows):
    """Accept a full run or an audit with only archived Dev receipts and no new scores."""
    if not rows:
        raise ValueError("Empty first-decision sample")
    scored = rows[0]["scores"] is not None
    records = []
    for r in rows:
        if (
            r["split"] not in ("train", "validation", "dev")
            or not isinstance(r["task_id"], str)
            or not r["task_id"]
            or r["risk"] not in RISK_GRID
            or type(r["pages"]) is not int
            or r["pages"] < 1
            or any(type(r[k]) is not bool for k in ("paired", "natural", "clean"))
            or not (r["paired"] or r["natural"])
            or (r["paired"] and not r["clean"])
            or r["teacher"] not in TOOLS[:3]
            or r["outcome"] not in (None, *TOOLS, "invalid", "other")
            or (r["outcome"] is not None) != (scored or r["split"] == "dev")
            or (r["scores"] is not None) != scored
        ):
            raise ValueError("Invalid first-decision label, metadata or measurement coverage")
        records.append({**r, "stats": _stats(r["scores"]) if scored else None})
    for group in _group(records, "task_id").values():
        if (
            len({(r["split"], r["pages"], r["clean"]) for r in group}) != 1
            or len({r["risk"] for r in group}) != len(group)
            or sum(r["natural"] for r in group) != int(group[0]["split"] != "dev")
        ):
            raise ValueError("Duplicate or inconsistent first-decision history")

    report = {}
    for split, subset in _group(records, "split").items():
        result = report[split] = {"inputs": len(subset)}
        natural = [r for r in subset if r["natural"]]
        paired = [r for r in subset if r["paired"]]
        clean = [r for r in natural if r["clean"]]
        if natural:
            result["natural"] = _summary(natural)
        if clean:
            result["natural_clean"] = _summary(clean)
        if paired:
            result["paired"] = {**_summary(paired), "high_minus_low": _contrast(paired)}
    return report
