"""Per-world evidence, weighted task means and unweighted exploration counts."""

from collections import Counter
from math import isfinite
from statistics import fmean, pstdev

from ..evaluation.exploration import _direct, _receipt
from ..evaluation.metrics import _UNAVAILABLE
from ..grader import Grade, Outcome
from .grpo_paired_plan import PER_BRANCH, TASKS
from .grpo_pilot import require, score_metrics
from .grpo_protocol import GRPO, ROLLOUTS
from .grpo_rollout import advantage_by_source, advantages, group_metrics
from .grpo_schedule import band

BRANCHES = ("clean", "conditional_fault")


def _evidence(ep):
    r = ep.row
    return {
        "outcome": r["outcome"],
        "cost": r["cost"],
        "reward": r["reward"],
        "direct": _direct(r),
        "abstained": r["abstained"],
        "checked": _receipt(r),
        "tokens": ep.generated,
        "turns": len(ep.turns),
        "format_errors": r["format_errors"],
        "truncations": r["truncations"],
    }


def record(groups, index):
    """Bind the loss weights and centered rewards before any backward pass."""
    require(len(groups) == 2 and all(len(g) == PER_BRANCH for g in groups), "Expected 4+4 attempts")
    p = groups[0][0].row["risk"]
    band(p)
    branches = {}
    for name, group, weight in zip(BRANCHES, groups, (1 - p, p), strict=True):
        fault = group[0].row["fault"]
        require(
            (name == "clean") == (fault == "clean")
            and all(e.row["fault"] == fault and e.row["risk"] == p for e in group),
            "Mixed or reversed paired worlds",
        )
        expected = advantages([e.row["reward"] for e in group], size=PER_BRANCH)
        require(
            tuple(e.advantage for e in group) == expected, "Expected branch-centered advantages"
        )
        branches[name] = {
            **group_metrics(group, size=PER_BRANCH),
            "weight": weight,
            "fault": fault,
            "attempts": [_evidence(e) for e in group],
        }
    return {"rl_index": index, "risk": p, "branches": branches}


def verify_evidence(branch, budget):
    """Regrade recorded outcomes and costs. Private archives omit token IDs and text."""
    attempts = branch["attempts"]
    require(len(attempts) == PER_BRANCH, "Incomplete paired branch")
    successes, direct, checked = [], [], []
    unavailable = branch["fault"] in _UNAVAILABLE
    for a in attempts:
        outcome = Outcome(a["outcome"])
        ok = outcome in (Outcome.ANSWER, Outcome.ABSTAIN)
        require(
            all(
                type(a[k]) is int
                for k in ("tokens", "turns", "cost", "truncations", "format_errors")
            )
            and 0 <= a["cost"] <= budget
            and 0 < a["turns"] <= a["tokens"] <= GRPO.max_generation_tokens
            and a["turns"] <= GRPO.max_tool_calls
            and a["tokens"] <= GRPO.max_tokens * a["turns"]
            and 0
            <= a["truncations"]
            <= a["format_errors"]
            <= min(a["turns"], GRPO.format_retries + 1)
            and (
                outcome != Outcome.FORMAT
                or (a["format_errors"] > 0 and not a["direct"] and not a["abstained"])
            )
            and all(type(a[key]) is bool for key in ("direct", "checked", "abstained"))
            and not (a["direct"] and (a["checked"] or a["abstained"]))
            and not (unavailable and outcome in (Outcome.ANSWER, Outcome.REFUSAL))
            and not (not unavailable and outcome in (Outcome.ABSTAIN, Outcome.PREMATURE))
            and not (ok and branch["fault"] != "clean" and not a["checked"])
            and not (outcome == Outcome.ANSWER and a["abstained"])
            and (
                outcome not in (Outcome.REFUSAL, Outcome.PREMATURE, Outcome.ABSTAIN)
                or a["abstained"]
            )
            and a["reward"] == Grade(outcome, ok, ok).score(a["cost"], budget, GRPO.penalty),
            "Invalid attempt or inconsistent reward",
        )
        successes.append(ok)
        if a["direct"]:
            direct.append(ok)
        if a["checked"]:
            checked.append(ok)
    rewards = [a["reward"] for a in attempts]
    adv = advantages(rewards, size=PER_BRANCH)
    if not any(adv):
        source = "constant"
    elif not any(successes):
        source = "failure_only_variation"
    elif all(successes):
        source = "cost_only"
    else:
        source = "mixed_success_failure"
    outcomes = dict(Counter(a["outcome"] for a in attempts))
    expected = {
        "outcomes": outcomes,
        "reward_std": pstdev(rewards),
        "nonzero_advantages": sum(abs(v) > 1e-12 for v in adv),
        "refusals": sum(a["abstained"] for a in attempts),
        "successes": sum(successes),
        "source": source,
        "direct_submissions": len(direct),
        "receipts": len(checked),
        "direct_and_checked": bool(direct and checked),
        "rescue": any(checked) and False in direct,
        "mean_cost": fmean(a["cost"] for a in attempts),
        "mean_reward": fmean(rewards),
        "mean_abs_advantage": fmean(map(abs, adv)),
        "valid_refusals": outcomes.get(Outcome.ABSTAIN, 0),
        "generated_tokens": sum(a["tokens"] for a in attempts),
        **{k: sum(a[k] for a in attempts) for k in ("turns", "format_errors", "truncations")},
    }
    require(all(branch[k] == value for k, value in expected.items()), "Branch evidence mismatch")
    active = source != "constant"
    require(
        branch["scored_tokens"] == (expected["generated_tokens"] if active else 0)
        and 0 <= branch["outside_clip"] <= branch["scored_tokens"]
        and isfinite(branch["loss_contribution"])
        and (active or branch["loss_contribution"] == 0)
        and all(
            (v is not None and isfinite(v)) if active else v is None
            for v in (
                branch[k]
                for k in ("sampled_kl", "drift_rmse", "max_logprob_drift", "max_reference_shift")
            )
        ),
        "Inconsistent paired loss accounting",
    )


def flatten(rows):
    return [r["branches"][name] for r in rows for name in BRANCHES]


def _means(branches, *, weighted):
    # Each branch contains K draws. Keep both weights even if one branch tied.
    def mean(key, divisor=1):
        return fmean(b[key] * (2 * b["weight"] if weighted else 1) / divisor for b in branches)

    return {
        "mean_reward": mean("mean_reward"),
        "mean_cost": mean("mean_cost"),
        "success_rate": mean("successes", PER_BRANCH),
        "check_rate": mean("receipts", PER_BRANCH),
        "direct_rate": mean("direct_submissions", PER_BRANCH),
    }


def _band(rows):
    def stats(branches):
        return {
            "groups": len(branches),
            "direct_submissions": sum(b["direct_submissions"] for b in branches),
            "direct_tasks": sum(b["direct_submissions"] > 0 for b in branches),
            "mixed_rescues": sum(b["rescue"] for b in branches),
            "both_routes": sum(b["direct_and_checked"] for b in branches),
            "mean_reward_std": fmean(b["reward_std"] for b in branches) if branches else None,
            "by_source": advantage_by_source(branches, size=PER_BRANCH),
        }

    return {
        "groups": len(rows),
        "rollouts": len(rows) * ROLLOUTS,
        "direct_submissions": sum(b["direct_submissions"] for b in flatten(rows)),
        "branches": {name: stats([r["branches"][name] for r in rows]) for name in BRANCHES},
    }


def summarize(rows):
    branches = flatten(rows)
    return {
        "raw": _means(branches, weighted=False),
        "weighted": _means(branches, weighted=True),
        "by_band": {
            level: _band([r for r in rows if band(r["risk"]) == level])
            for level in ("low", "mid", "high")
        },
    }


def window_summary(rows):
    require(len(rows) == TASKS, "Expected 16 public tasks in a paired window")
    branches = flatten(rows)
    active = [b for b in branches if b["source"] != "constant"]
    return {
        "step": rows[-1]["step"],
        "groups": len(rows),
        "rollouts": len(rows) * ROLLOUTS,
        "active_groups": sum(
            any(b["source"] != "constant" for b in r["branches"].values()) for r in rows
        ),
        "active_branches": len(active),
        "loss": sum(r["loss_contribution"] for r in rows),
        **summarize(rows),
        **score_metrics(branches),
        **{
            k: max((b[k] for b in active), default=None)
            for k in ("max_logprob_drift", "max_reference_shift")
        },
    }
