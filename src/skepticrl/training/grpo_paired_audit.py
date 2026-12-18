"""Public aggregates for a completed paired Train pilot, computed without inference."""

from collections import Counter
from math import comb, isfinite
from statistics import fmean

from ..benchmark.store import digest, encode
from ..grader import Outcome
from . import grpo_continuous as continuous
from . import grpo_pair_stats as pairs
from . import grpo_pilot as pilot
from .grpo_paired_metrics import BRANCHES
from .grpo_paired_plan import PER_BRANCH, UPDATES
from .grpo_schedule import band


def _directions(before, after):
    def values(rows):
        return pairs._values([continuous._stats(r["scores"]) for r in rows], "log_odds")

    start, end = values(before), values(after)
    result = {}
    for key in ("low", "high", "gap"):
        changes = pairs._subtract(end[key], start[key])
        result[key] = {
            "increases": sum(x > 0 for x in changes),
            "decreases": sum(x < 0 for x in changes),
            "post_positive": sum(x > 0 for x in end[key]),
        }
    return result


def _transitions(panels):
    """Count changes on the same cases, including switches between evidence tools."""
    before, after = (panels[k]["rows"] for k in ("before", "after"))
    counts = {kind: Counter() for kind in ("low", "high", "recoverable", "unavailable")}
    for x, y in zip(before, after, strict=True):
        pilot.require(
            (x["case_id"], x["kind"]) == (y["case_id"], y["kind"]),
            "Unmatched greedy cases",
        )
        counts[x["kind"]][f"{x['outcome']} -> {y['outcome']}"] += 1
    return counts


def _covariance(branch):
    """Population covariance over the K recorded attempts, including constant branches."""
    return fmean(
        (a["checked"] - branch["receipts"] / PER_BRANCH) * (a["reward"] - branch["mean_reward"])
        for a in branch["attempts"]
    )


def _branch_counts(branches):
    def outcomes(key):
        selected = [a for b in branches for a in b["attempts"] if a[key]]
        return {
            "attempts": len(selected),
            "successes": sum(a["outcome"] in (Outcome.ANSWER, Outcome.ABSTAIN) for a in selected),
        }

    return {
        "direct": outcomes("direct"),
        "with_receipt": outcomes("checked"),
        "sources": Counter(b["source"] for b in branches),
        "rescues": sum(b["rescue"] for b in branches),
        "both_routes": sum(b["direct_and_checked"] for b in branches),
    }


def _coverage(rows):
    # Uniformly keep two attempts without replacement per world. Exactly one direct
    # and one receipt have to survive in EACH world. Other outcomes cannot form a pair.
    both = 0
    favorable = 0
    for row in rows:
        clean, fault = (row["branches"][key] for key in BRANCHES)
        if clean["direct_and_checked"] and fault["direct_and_checked"]:
            both += 1
        favorable += (
            clean["direct_submissions"]
            * clean["receipts"]
            * fault["direct_submissions"]
            * fault["receipts"]
        )
    return {
        "both_routes_in_both_worlds": both,
        "expected_tasks_after_thinning_2_plus_2": favorable / comb(PER_BRANCH, 2) ** 2,
    }


def _signals(rows):
    def mean_covariance(tasks):
        if not tasks:
            return None
        return fmean(
            sum(b["weight"] * _covariance(b) for b in row["branches"].values()) for row in tasks
        )

    result = {}
    for level in ("low", "mid", "high", "all"):
        tasks = [r for r in rows if level == "all" or band(r["risk"]) == level]
        windows = [[r for r in tasks if r["step"] == s] for s in range(1, UPDATES + 1)]
        faults = [r["branches"]["conditional_fault"] for r in tasks]
        result[level] = {
            "mixed_faults": sum(b["source"] == "mixed_success_failure" for b in faults),
            "fault_rescues": sum(b["rescue"] for b in faults),
            "tasks": len(tasks),
            "tasks_by_step": [len(w) for w in windows],
            "weighted_covariance": mean_covariance(tasks),
            "weighted_covariance_by_step": [mean_covariance(w) for w in windows],
            **_coverage(tasks),
        }
    return result


def _window(step):
    low = step["by_band"]["low"]
    return {
        "step": step["step"],
        "rollouts": step["rollouts"],
        "active_branches": step["active_branches"],
        "adapter_changed": step["adapter_changed"],
        "grad_norm": step["grad_norm"],
        "sampled_kl": step["sampled_kl"],
        "outside_clip_fraction": step["outside_clip_fraction"],
        "fault_rescues": sum(
            window["branches"]["conditional_fault"]["mixed_rescues"]
            for window in step["by_band"].values()
        ),
        "low_direct": low["direct_submissions"],
        "low_rollouts": low["rollouts"],
        "raw": step["raw"],
        "weighted": step["weighted"],
    }


def audit(root, smoke):
    """Check the sealed archives before reporting a three-step, reload-matched endpoint."""
    run = pilot.check(root, smoke=smoke)
    pilot.require(
        run["mode"] == "paired" and len(run["steps"]) == UPDATES,
        "Expected a completed three-update paired pilot",
    )
    curves = run["continuous"]
    pilot.require(curves["after"] == curves[f"step_{UPDATES}"], "Reload scores differ")
    for key in ("training_seconds", "elapsed_seconds"):
        pilot.require(isfinite(run[key]) and run[key] >= 0, "Invalid paired duration")
    before, after = (curves[k]["rows"] for k in ("before", "after"))
    monitor = run["monitor"]
    rows = run["groups"]
    return {
        "schema": "orders-grpo-paired-audit-v1",
        "split": "train",
        "source_sha256": digest(encode(run)),
        "reloaded_sha256": run["reloaded_sha256"],
        "decision": monitor["decision"],
        "reasons": monitor["reasons"],
        "continuous": monitor["continuous"],
        "history_stats": pairs.summarize(before, after, include_midpoint=True),
        "history_counts": _directions(before, after),
        "greedy": monitor["counts"],
        "greedy_transitions": _transitions(run["panels"]),
        "training": {
            "tasks": len(rows),
            "updates": len(run["steps"]),
            "rollouts": sum(step["rollouts"] for step in run["steps"]),
            "training_seconds": run["training_seconds"],
            "elapsed_seconds": run["elapsed_seconds"],
            "pre_update_windows": [_window(step) for step in run["steps"]],
            "branches": {
                name: _branch_counts([r["branches"][name] for r in rows]) for name in BRANCHES
            },
        },
        "post_hoc": _signals(rows),
    }
