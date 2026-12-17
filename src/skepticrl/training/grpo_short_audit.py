"""Train-only, offline comparison of the archived short GRPO runs."""

from collections import Counter
from math import fsum, prod
from statistics import fmean

from ..benchmark.store import digest, encode
from ..env import make
from ..grader import Outcome
from ..policies import _plan
from ..scenario import Settings, sample_fault
from . import grpo_break_even as scripted
from . import grpo_continuous as continuous
from . import grpo_pair_stats as paired
from . import grpo_pilot as pilot
from . import grpo_short as short
from .grpo_pilot import require
from .grpo_protocol import ROLLOUTS
from .grpo_schedule import WINDOW, band
from .sampling import plan_cases

_FAULTS = ("truncation", "stale", "unrecoverable", "unrecoverable_stale")
_TIMING = {"rollout_seconds", "rollout_and_backward_seconds"}


def _verified_case(row):
    # The quota arm replaces individual slots. Never replay it as a contiguous slice.
    case = plan_cases("rl", 1, offset=row["rl_index"])[0]
    cfg = Settings(**case.options)
    require(
        cfg.fault == "sample"
        and cfg.failure_rate == "train"
        and cfg.risk == row["risk"]
        and sample_fault(cfg) == row["fault"],
        "Archived group differs from the calibrated Train draw",
    )
    outcomes = row["outcomes"]
    refused = outcomes.get(Outcome.ABSTAIN, 0)
    require(
        all(k in tuple(Outcome) and type(n) is int and n >= 0 for k, n in outcomes.items())
        and sum(outcomes.values()) == ROLLOUTS
        and row["successes"] == outcomes.get(Outcome.ANSWER, 0) + refused
        and row["valid_refusals"] == refused,
        "Inconsistent rollout outcomes",
    )
    return case


def _prefix(options, fault):
    """Public history up to the choice of direct compute or extra evidence."""
    env = make(**(options | {"fault": fault}))
    public = env.reset()
    history = [public]
    route = _plan(public, "count")
    action = next(route)
    while action["name"] in ("query_orders", "merge"):
        result = env.step(action)
        history.append((action, result["observation"]))
        action = route.send(result["observation"])
    require(action["name"] == "count_orders", "Unexpected check prefix")
    return history


def _contrast(case, row):
    clean = _prefix(case.options, "clean")
    require(
        all(_prefix(case.options, fault) == clean for fault in _FAULTS),
        "The public decision history changed across hidden branches",
    )
    risk = row["risk"]
    loss, gain = scripted._margins(case, risk)
    count, direct = (
        scripted._replay(case.options, row["fault"], route)["reward"]
        for route in ("count", "direct")
    )
    return count - direct, risk * gain - (1 - risk) * loss


def _routes(rows, contrasts):
    summary = {}
    for label in ("low", "mid", "high", "all"):
        values = [
            contrasts[r["rl_index"]] for r in rows if label == "all" or band(r["risk"]) == label
        ]
        summary[label] = {
            "tasks": len(values),
            "as_drawn": fmean(v[0] for v in values) if values else None,
            "expected": fmean(v[1] for v in values) if values else None,
            "count_better_in_expectation": sum(v[1] > 0 for v in values),
        }
    return summary


def _window(rows):
    mixed = [r for r in rows if r["source"] == "mixed_success_failure"]
    total = fsum(r["mean_abs_advantage"] for r in rows)
    low = [r for r in rows if band(r["risk"]) == "low"]
    return {
        "groups": len(rows),
        "bands": dict(Counter(band(r["risk"]) for r in rows)),
        "sources": dict(Counter(r["source"] for r in rows)),
        "mixed_abs_advantage_share": (
            fsum(r["mean_abs_advantage"] for r in mixed) / total if total else None
        ),
        "faults": sum(r["fault"] != "clean" for r in rows),
        "expected_faults": fsum(r["risk"] for r in rows),
        "p_no_fault_if_redrawn": prod(1 - r["risk"] for r in rows),
        "attempts": len(rows) * ROLLOUTS,
        "successes": sum(r["successes"] for r in rows),
        "mean_reward": fmean(r["mean_reward"] for r in rows),
        "low_direct": sum(r["direct_submissions"] for r in low),
        "low_attempts": len(low) * ROLLOUTS,
    }


def _baseline(a, b):
    def observations(row):
        return {k: v for k, v in row.items() if k not in _TIMING}

    short.validate_pair(a, b)
    require(a["preflight"] == b["preflight"], "Different Full preflights")
    for key in ("continuous", "panels"):
        require(a[key]["before"] == b[key]["before"], "Different starting observations")
    matched = 0
    for x, y in zip(a["groups"][:WINDOW], b["groups"][:WINDOW], strict=True):
        if x["rl_index"] == y["rl_index"]:
            require(observations(x) == observations(y), "Shared first-step observations differ")
            matched += 1
    require(matched == b["plan"]["matched_slots"][0], "Different first-step overlap")
    return matched


def _change(before, current):
    stats = paired.summarize(before, current, include_midpoint=True)
    return {key: metrics["log_odds"] for key, metrics in stats["change"].items()}


def _summary(run, contrasts):
    first = run["groups"][:WINDOW]
    curves, panel = run["continuous"], run["panels"]["after"]["rows"]
    before, current = curves["before"]["rows"], curves["step_1"]["rows"]
    monitor = run["monitor"]
    signs = {}
    for kind in ("low", "high"):
        shifts = [
            continuous._stats(y["scores"])["log_odds"] - continuous._stats(x["scores"])["log_odds"]
            for x, y in zip(before, current, strict=True)
            if x["kind"] == kind
        ]
        signs[kind] = {"up": sum(x > 0 for x in shifts), "down": sum(x < 0 for x in shifts)}
    faults = [r for r in panel if r["kind"] in ("recoverable", "unavailable")]
    return {
        "source_sha256": digest(encode(run)),
        "updates": len(run["steps"]),
        "decision": monitor["decision"],
        "reasons": monitor["reasons"],
        "continuous": monitor["continuous"],
        "greedy_after_reload": monitor["counts"]["after"],
        "fault_outcomes_after_reload": {
            name: dict(Counter(r["outcome"] for r in faults if r["checked"] is receipt))
            for name, receipt in (("with_receipt", True), ("without_receipt", False))
        },
        "pre_update_windows": [
            _window(run["groups"][i : i + WINDOW]) for i in range(0, len(run["groups"]), WINDOW)
        ],
        "first_update": {
            "log_odds_change_vs_full": _change(before, current),
            "log_odds_directions": signs,
            "scripted_count_minus_direct": _routes(first, contrasts),
        },
    }


def audit(root_a, root_b, *, smoke):
    """Compare only step one at equal budgets. Report each reloaded endpoint separately."""
    a, b = (pilot.check(root, smoke=smoke) for root in (root_a, root_b))
    matched = _baseline(a, b)
    contrasts = {}
    for run in (a, b):
        curves = run["continuous"]
        require(curves["after"] == curves[f"step_{len(run['steps'])}"], "Reload scores differ")
        for i, row in enumerate(run["groups"]):
            case = _verified_case(row)
            if i < WINDOW and row["rl_index"] not in contrasts:
                contrasts[row["rl_index"]] = _contrast(case, row)
    require(len(contrasts) == 2 * WINDOW - matched, "Unexpected first-step overlap")
    return {
        "schema": "orders-grpo-short-audit-v1",
        "split": "train",
        "bootstrap": paired.protocol(),
        "matched_first_step_slots": matched,
        "verified_first_step_prefixes": len(contrasts),
        "greedy_full": a["monitor"]["counts"]["before"],
        "arms": {"a": _summary(a, contrasts), "b": _summary(b, contrasts)},
        "first_step_log_odds_b_minus_a": _change(
            a["continuous"]["step_1"]["rows"], b["continuous"]["step_1"]["rows"]
        ),
    }
