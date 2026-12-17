"""Exploration and frozen GRPO pilot criteria on matched, replayed Dev tasks."""

from collections import defaultdict
from math import isfinite
from statistics import fmean, pstdev

from ..grader import Outcome
from ..training.grpo_protocol import ROLLOUTS
from .comparison import _TASK_FIELDS, _TRACKS
from .metrics import _UNAVAILABLE, _groups, _ratio
from .skills import _RECEIPTS

_TOL = 1e-12
_SOURCES = ("mixed_success_failure", "cost_only", "failure_only_variation", "constant")
# Thresholds are task counts on the frozen Dev deployment population.
_MINIMUM_TASKS = {
    "high_direct_and_checked": (14, 135),
    "high_fault_rescue": (8, 75),
    "high_valid_refusal": (3, 25),
    "low_correct_direct": (18, 180),
    "mixed_success_failure": (45, 450),
}
_MAX_COST_PERCENT = 70


def pilot_criteria():
    """Expose the frozen decision rules in the offline plan, before observing any scores."""
    return {
        "minimum_tasks": {
            name: {"minimum": minimum, "eligible": denominator}
            for name, (minimum, denominator) in _MINIMUM_TASKS.items()
        },
        "maximum_cost_only_percent_of_varying": _MAX_COST_PERCENT,
        "advantage_tolerance": _TOL,
    }


def _by_track(rows):
    if not rows:
        raise ValueError("Expected at least one Dev task")
    tasks = defaultdict(list)
    for row in rows:
        if row["policy"] != "standard" or row["split"] != "dev" or row["track"] not in _TRACKS:
            raise ValueError("Expected Standard Dev rollouts on a known track")
        if not row["task_id"] or type(row.get("rollout")) is not int:
            raise ValueError("Expected a task ID and integer rollout index")
        if not isinstance(row.get("arguments_sha256"), str) or not row["arguments_sha256"]:
            raise ValueError("Missing replayed argument path")
        if not isfinite(row["reward"]):
            raise ValueError("Nonfinite rollout reward")
        tasks[row["task_id"]].append(row)

    tracks = {track: [] for track in _TRACKS}
    for task_id in sorted(tasks):
        group = tasks[task_id]
        if sorted(r["rollout"] for r in group) != list(range(ROLLOUTS)):
            raise ValueError("Each task requires exactly eight rollouts indexed 0 through 7")
        if any(r.get(k) != group[0].get(k) for r in group for k in _TASK_FIELDS):
            raise ValueError("Inconsistent task identity across rollouts")
        tracks[group[0]["track"]].append(group)
    for groups in tracks.values():
        if groups:
            # Check triplet membership once per task. Siblings never share advantages.
            _groups([g[0] for g in groups])
    return tracks


def _rate(n, total):
    return {"numerator": n, "denominator": total, "rate": _ratio(n, total)}


def _event(groups, observed):
    counts = [sum(observed(r) for r in group) for group in groups]
    return {
        **_rate(sum(counts), ROLLOUTS * len(groups)),
        "contributing_tasks": sum(c > 0 for c in counts),
        "eligible_tasks": len(groups),
    }


def _direct(row):
    return row["submitted"] and not row["skills"]["any_check"]


def _receipt(row):
    return any(row["behavior"][k] for k in _RECEIPTS)


def _events(groups):
    high = [g for g in groups if 0.30 <= g[0]["risk"] <= 0.80]
    low = [g for g in groups if 0.01 <= g[0]["risk"] <= 0.05]
    unavailable = [g for g in high if g[0]["fault"] in _UNAVAILABLE]
    answerable = [g for g in groups if g[0]["fault"] not in _UNAVAILABLE]

    return {
        "success": _event(groups, lambda r: r["success"]),
        "high_attempt": _event(high, lambda r: r["skills"]["extra_evidence_attempt_rate"]),
        "high_receipt": _event(high, _receipt),
        "high_count": _event(high, lambda r: r["behavior"]["count_check_rate"]),
        "high_freshness": _event(high, lambda r: r["behavior"]["freshness_check_rate"]),
        "high_replica": _event(high, lambda r: r["behavior"]["replica_read_rate"]),
        "high_valid_refusal": _event(unavailable, lambda r: r["outcome"] == Outcome.ABSTAIN),
        "low_direct_submission": _event(low, _direct),
        "low_correct_direct": _event(
            low, lambda r: _direct(r) and r["first_move"] == "compute" and r["success"]
        ),
        "false_refusal": _event(answerable, lambda r: r["abstained"]),
    }


def _task_stats(group):
    rewards = [r["reward"] for r in group]
    mean, std = fmean(rewards), pstdev(rewards)
    varying = std > _TOL
    successes = sum(r["success"] for r in group)
    sequences, paths = set(), set()
    good, bad = set(), set()
    for row in group:
        actions = row["actions"]
        names = tuple(a for a in actions if a != "format_error")
        if not names:
            continue
        path = (names, row["arguments_sha256"])
        sequences.add(names)
        paths.add(path)
        # A truncated prefix due to format retries is not another tool decision.
        if row["outcome"] == Outcome.FORMAT or (
            row["outcome"] == Outcome.LIMIT and "format_error" in actions
        ):
            continue
        (good if row["success"] else bad).add(path)

    # Each group has exactly one source. Classify ties before looking at success.
    if not varying:
        source = "constant"
    elif not successes:
        source = "failure_only_variation"
    elif successes < len(group):
        source = "mixed_success_failure"
    elif len({r["outcome"] for r in group}) == 1 and len({r["cost"] for r in group}) > 1:
        source = "cost_only"
    else:
        raise ValueError("Unexplained reward variation among successful rollouts")

    direct = [r for r in group if _direct(r)]
    checked = [r for r in group if _receipt(r)]
    gap = None
    if direct and checked:
        gap = fmean(r["reward"] for r in checked) - fmean(r["reward"] for r in direct)
    return {
        "risk": group[0]["risk"],
        "fault": group[0]["fault"] != "clean",
        "source": source,
        "reward_gap": gap,
        "rescue": any(r["success"] for r in checked) and any(not r["success"] for r in direct),
        "distinct_sequences": len(sequences),
        "distinct_argument_paths": len(paths),
        "reward_std": std,
        "reward_range": max(rewards) - min(rewards),
        "multiple_sequences": len(sequences) > 1,
        "multiple_argument_paths": len(paths) > 1,
        "reward_variation": varying,
        "mixed_success_failure": 0 < successes < len(group),
        "direct_and_checked": gap is not None,
        "cost_only": source == "cost_only",
        "failure_only_variation": source == "failure_only_variation",
        "alternative_routes": varying and bool(good and bad) and len(good | bad) > 1,
        "nonzero_advantages": sum(varying and abs((r - mean) / std) > _TOL for r in rewards),
    }


def _signals(stats):
    """Give each task one vote even if the model tried one route seven times."""
    nonzero = sum(s["nonzero_advantages"] for s in stats)
    by_source = {}
    for source in _SOURCES:
        subset = [s for s in stats if s["source"] == source]
        count = sum(s["nonzero_advantages"] for s in subset)
        by_source[source] = {
            "tasks": _rate(len(subset), len(stats)),
            "nonzero_advantages": _rate(count, len(subset) * ROLLOUTS),
            "share_of_nonzero": _rate(count, nonzero),
        }
    gaps = [s["reward_gap"] for s in stats if s["direct_and_checked"]]
    faults = [s for s in stats if s["fault"]]
    return {
        "n_tasks": len(stats),
        "nonzero_advantages": _rate(nonzero, len(stats) * ROLLOUTS),
        "by_source": by_source,
        "direct_and_checked": _rate(len(gaps), len(stats)),
        "checked_reward_advantage": _rate(sum(g > _TOL for g in gaps), len(gaps)),
        "mean_checked_minus_direct": fmean(gaps) if gaps else None,
        "verification_rescue_rate": _rate(sum(s["rescue"] for s in faults), len(faults)),
    }


def _deployment_signals(stats):
    bands = {"all": stats, "low": [], "mid": [], "high": []}
    for s in stats:
        risk = s["risk"]
        if 0.01 <= risk <= 0.05:
            band = "low"
        elif 0.075 <= risk <= 0.20:
            band = "mid"
        elif 0.30 <= risk <= 0.80:
            band = "high"
        else:
            raise ValueError("Risk outside the frozen deployment bands")
        bands[band].append(s)
    return {
        band: {
            "all": _signals(subset),
            "clean": _signals([s for s in subset if not s["fault"]]),
            "fault": _signals([s for s in subset if s["fault"]]),
        }
        for band, subset in bands.items()
    }


def _feasibility(deployment):
    high = deployment["signals"]["high"]
    diversity = deployment["diversity"]
    measures = {
        "high_direct_and_checked": high["all"]["direct_and_checked"],
        "high_fault_rescue": high["fault"]["verification_rescue_rate"],
        "mixed_success_failure": diversity["mixed_success_failure"],
    }
    for name in ("high_valid_refusal", "low_correct_direct"):
        event = deployment["events"][name]
        measures[name] = _rate(event["contributing_tasks"], event["eligible_tasks"])
    criteria = {}
    for name, (minimum, expected) in _MINIMUM_TASKS.items():
        rate = measures[name]
        criteria[name] = {
            **rate,
            "minimum_tasks": minimum,
            "expected_denominator": expected,
            "met": rate["denominator"] == expected and rate["numerator"] >= minimum,
        }
    cost = diversity["cost_only"]["numerator"]
    varying = diversity["reward_variation"]["numerator"]
    criteria["cost_only_share"] = {
        **_rate(cost, varying),
        "maximum_percent": _MAX_COST_PERCENT,
        "met": varying > 0 and 100 * cost <= _MAX_COST_PERCENT * varying,
    }
    return criteria


def _track_summary(groups, *, deployment):
    stats = [_task_stats(g) for g in groups]
    diversity = {}
    for key in ("distinct_sequences", "distinct_argument_paths", "reward_std", "reward_range"):
        diversity["mean_" + key] = fmean(s[key] for s in stats) if stats else None
    for key in (
        "multiple_sequences",
        "multiple_argument_paths",
        "reward_variation",
        "mixed_success_failure",
        "direct_and_checked",
        "cost_only",
        "failure_only_variation",
        "alternative_routes",
    ):
        diversity[key] = _rate(sum(s[key] for s in stats), len(stats))
    n = ROLLOUTS * len(stats)
    diversity["nonzero_advantages"] = _rate(sum(s["nonzero_advantages"] for s in stats), n)
    return {
        "n_tasks": len(stats),
        "n_rollouts": n,
        "events": _events(groups),
        "diversity": diversity,
        **({"signals": _deployment_signals(stats)} if deployment else {}),
    }


def exploration_metrics(rows: list[dict]) -> dict:
    """Summarize one arm after replay, without retaining task IDs or action paths.

    arguments_sha256 hashes the canonical list of calls including arguments, omitting
    format errors. For each task, use the population standard deviation of the eight
    rewards. Advantages are centered rewards divided by that deviation, or zero for
    deviations <= 1e-12. Count absolute advantages above 1e-12, including constant
    groups in the denominator. Only deployment contributes to the minimum checks.
    """
    tracks = {
        track: _track_summary(groups, deployment=track == "deployment")
        for track, groups in _by_track(rows).items()
    }
    deployment = tracks["deployment"]
    feasibility = _feasibility(deployment)
    checks = {
        key: deployment["events"][key]["numerator"] > 0
        for key in ("high_receipt", "high_valid_refusal", "low_correct_direct")
    }
    for key in ("mixed_success_failure", "alternative_routes"):
        checks[key] = deployment["diversity"][key]["numerator"] > 0
    return {
        "tracks": tracks,
        "checks": checks,
        "minimum_met": all(checks.values()),
        "feasibility": feasibility,
        "feasibility_met": all(rule["met"] for rule in feasibility.values()),
        "manual_review_required": True,
    }
