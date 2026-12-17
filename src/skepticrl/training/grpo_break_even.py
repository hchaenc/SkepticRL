"""Train control sensitivity analysis, conditional on the original Pilot switches.

These are fixed scripted routes, not estimates of the model's fault responses.
The simulator holds each seed, latent gap and prices fixed. Forcing a fault can
change the hidden ledger. Matching clean costs and grades does not prove that
the agent took the same actions or would recover as reliably as the script.
"""

from collections import defaultdict
from math import isclose
from statistics import fmean, median

from ..env import make
from ..policies import _plan
from .grpo_pilot import paired_controls
from .sampling import plan_cases


def _replay(options, fault, route):
    # Pin the count branch of Adaptive+ without asking its router to choose.
    env = make(**(options | {"fault": fault}))
    plan = _plan(env.reset(), route)
    action = next(plan)
    while True:
        result = env.step(action)
        if result["done"]:
            return result
        action = plan.send(result["observation"])


def _margins(case, risk, observed=None):
    options = case.options
    task = make(**options).reset()
    if task["failure_rate"] != risk:
        raise ValueError("Advertised risk differs from Train plan")
    clean = []
    for i, route in enumerate(("direct", "count")):
        result = _replay(options, "clean", route)
        row = observed[i] if observed else None
        if row is not None and not (
            row["fault"] == "clean"
            and row["cost"] == result["info"]["execution_cost"]
            and row["outcome"] == result["info"]["outcome"]
            and isclose(row["reward"], result["reward"], abs_tol=1e-12)
        ):
            raise ValueError("Added-check control does not match scripted clean costs and grades")
        clean.append(result["reward"])

    def fault_delta(fault):
        check = _replay(options, fault, "count")
        direct = _replay(options, fault, "direct")
        return check["reward"] - direct["reward"]

    # scenario.sample_fault draws staleness with probability 1/2 independently
    # of repairability. The real grader prices replica reads and valid refusals.
    q = task["recoverability"]
    repaired = fmean(map(fault_delta, ("truncation", "stale")))
    refused = fmean(map(fault_delta, ("unrecoverable", "unrecoverable_stale")))
    loss, gain = clean[0] - clean[1], q * repaired + (1 - q) * refused
    if not (loss > 0 and gain > 0):
        raise ValueError("No interior direct vs count-first crossing")
    return loss, gain


def training_margins(report):
    """Compare fixed routes at the advertised risk, including every observed training task."""
    rows = report["groups"]
    cases = plan_cases("rl", len(rows), offset=report["plan"]["indices"][0])
    bands = defaultdict(list)
    mixed = []
    for row, case in zip(rows, cases, strict=True):
        risk = row["risk"]
        loss, gain = _margins(case, risk)
        delta = risk * gain - (1 - risk) * loss
        bands[risk].append(delta)
        if row["source"] == "mixed_success_failure":
            mixed.append(delta)

    def describe(deltas):
        return {
            "n": len(deltas),
            "count_better": sum(d > 0 for d in deltas),
            "direct_better": sum(d < 0 for d in deltas),
            "mean_delta": fmean(deltas) if deltas else None,
        }

    return {
        "by_advertised_risk": {str(risk): describe(ds) for risk, ds in sorted(bands.items())},
        "mixed_success_failure": describe(mixed),
    }


def summarize_break_even(report):
    """Solve (1-p) * clean_loss = p * fault_gain for direct vs count-first.

    A common-risk crossing of mean rewards differs from a mean of crossings.
    Restrict analysis to all original unchecked-to-checked pairs, without
    selecting by price, advertised risk or the result of any replay.
    """
    controls = report["controls"]
    paired_controls(controls)
    switches = [
        (a, b)
        for a, b in zip(controls["before"], controls["after"], strict=True)
        if not a["checked"] and b["checked"]
    ]
    if report["mode"] != "pilot" or not switches:
        raise ValueError("Expected Pilot Train controls with added checks")
    losses, gains, thresholds, deltas = [], [], [], []
    for a, b in switches:
        p = a["risk"]
        case = plan_cases("rl", 1, offset=a["rl_index"])[0]
        loss, gain = _margins(case, p, (a, b))
        losses.append(loss)
        gains.append(gain)
        thresholds.append(loss / (loss + gain))
        deltas.append(p * gain - (1 - p) * loss)
    return {
        "scope": "added_check_train_controls",
        "routes": ["direct", "scripted_count_first"],
        "n": len(switches),
        "mean_clean_loss": fmean(losses),
        "mean_fault_gain": fmean(gains),
        "common_risk_crossing": fmean(losses) / (fmean(losses) + fmean(gains)),
        "per_task_crossing": {
            "min": min(thresholds),
            "median": median(thresholds),
            "max": max(thresholds),
        },
        "count_better_at_advertised_risk": sum(delta > 0 for delta in deltas),
        "mean_delta_at_advertised_risk": fmean(deltas),
    }
