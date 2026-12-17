"""Descriptive reward and route diagnostics for an already verified Train pilot."""

from collections import Counter
from itertools import groupby
from math import fsum

from ..evaluation.exploration import _SOURCES
from ..scenario import FAULTS, RISK_GRID
from .grpo_protocol import ROLLOUTS
from .grpo_rollout import advantage_by_source

_BANDS = ("low", "mid", "high")
_CHANGES = {
    (False, True): "added",
    (True, False): "removed",
    (True, True): "kept",
    (False, False): "never",
}


def _band(row):
    risk = row["risk"]
    if risk not in RISK_GRID or row["fault"] not in FAULTS or row["fault"] == "sample":
        raise ValueError("Unknown Train risk or actual fault")
    return "low" if risk <= 0.05 else "high" if risk >= 0.30 else "mid"


def _validate_group(row):
    source, magnitude = row["source"], row["mean_abs_advantage"]
    if (
        source not in _SOURCES
        or type(row["step"]) is not int
        or row["step"] < 1
        or type(magnitude) not in (float, int)
        or not 0 <= magnitude <= 2
        or (magnitude == 0) != (source == "constant")
        or any(
            type(row[k]) is not int or not 0 <= row[k] <= ROLLOUTS
            for k in ("successes", "receipts", "direct_submissions")
        )
        or row["receipts"] + row["direct_submissions"] > ROLLOUTS
        or type(row["rescue"]) is not bool
    ):
        raise ValueError("Invalid rollout counts or advantage")
    n = row["successes"]
    if (
        (source == "mixed_success_failure") != (0 < n < ROLLOUTS)
        or (source == "cost_only" and n != ROLLOUTS)
        or (source == "failure_only_variation" and n)
        or (
            row["rescue"]
            and not (0 < n < ROLLOUTS and row["receipts"] and row["direct_submissions"])
        )
    ):
        raise ValueError("Inconsistent reward source or rescue")


def _slice(rows):
    # This sum describes sampled rewards only. Gradients and route-specific
    # signed advantages cannot be inferred from group means.
    total = ROLLOUTS * fsum(r["mean_abs_advantage"] for r in rows)
    sources = advantage_by_source(rows)
    for stats in sources.values():
        mass = (stats["mean_abs_advantage"] or 0.0) * stats.pop("rollouts")
        stats.update(abs_advantage_sum=mass, abs_advantage_share=mass / total if total else None)
    return {
        "groups": len(rows),
        "abs_advantage_sum": total,
        "mixed_rescues": sum(r["rescue"] for r in rows),
        "by_source": sources,
    }


def _by_risk(rows):
    return {k: _slice([r for r in rows if _band(r) == k]) for k in _BANDS}


def _control_summary(controls):
    pairs = list(zip(controls["before"], controls["after"], strict=True))
    seen = set()
    for a, b in pairs:
        if (
            any(a[k] != b[k] for k in ("rl_index", "risk", "fault"))
            or type(a["rl_index"]) is not int
            or a["rl_index"] in seen
            or any(
                type(r["rl_index"]) is not int
                or r["rl_index"] < 0
                or type(r["checked"]) is not bool
                or type(r["success"]) is not bool
                or type(r["reward"]) not in (float, int)
                or not -1 <= r["reward"] <= 1
                or type(r["cost"]) is not int
                or r["cost"] < 0
                for r in (a, b)
            )
        ):
            raise ValueError("Invalid or mismatched control pair")
        seen.add(a["rl_index"])

    # Gross losses keep the share interpretable when improvements offset losses.
    def loss(items):
        return fsum(max(0, a["reward"] - b["reward"]) for a, b in items)

    total_loss = loss(pairs)

    def summary(items):
        n = len(items)
        cost = sum(b["cost"] - a["cost"] for a, b in items)
        reward = fsum(b["reward"] - a["reward"] for a, b in items)
        return {
            "n": n,
            "added": sum(not a["checked"] and b["checked"] for a, b in items),
            "removed": sum(a["checked"] and not b["checked"] for a, b in items),
            "fixed": sum(not a["success"] and b["success"] for a, b in items),
            "regressed": sum(a["success"] and not b["success"] for a, b in items),
            "cost_delta_sum": cost,
            "cost_delta_mean": cost / n if n else None,
            "reward_delta_sum": reward,
            "reward_delta_mean": reward / n if n else None,
            "reward_loss_share": loss(items) / total_loss if total_loss else None,
        }

    return {
        "all": summary(pairs),
        "by_change": {
            name: summary([(a, b) for a, b in pairs if (a["checked"], b["checked"]) == key])
            for key, name in _CHANGES.items()
        },
        "by_risk": {k: summary([p for p in pairs if _band(p[0]) == k]) for k in _BANDS},
        "added_risk_counts": dict(
            sorted(
                Counter(
                    str(a["risk"]) for a, b in pairs if not a["checked"] and b["checked"]
                ).items()
            )
        ),
    }


def summarize_signal(report):
    """Only aggregate validated Pilot rows. Never recover individual actions from counts."""
    rows = report["groups"]
    if report["mode"] != "pilot" or not rows:
        raise ValueError("Expected a nonempty Pilot")
    for row in rows:
        _validate_group(row)
    steps = []
    for step, group in groupby(rows, key=lambda r: r["step"]):
        if step != len(steps) + 1:
            raise ValueError("Invalid update order")
        window = list(group)
        bands = Counter(map(_band, window))
        steps.append(
            {
                "step": step,
                "risk_counts": {k: bands[k] for k in _BANDS},
                **_slice(window),
            }
        )
    early = [r for r in rows if r["step"] <= 4]
    return {
        "all": _slice(rows),
        "first_four": {
            **_slice(early),
            "steps_observed": min(len(steps), 4),
            "by_risk": _by_risk(early),
        },
        "by_step": steps,
        "by_risk": _by_risk(rows),
        "by_fault": {
            "clean": _slice([r for r in rows if r["fault"] == "clean"]),
            "fault": _slice([r for r in rows if r["fault"] != "clean"]),
        },
        "controls": _control_summary(report["controls"]),
    }
