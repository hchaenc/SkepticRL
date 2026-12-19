"""Multi-turn Dev behavior of Full 238 and the two step-48 continuations."""

from math import isfinite

from ..agents import compact_plan, sft_eval
from .compact_report import add_slices
from .comparison_report import _primary, _rate, _table

# compare_policies uses right minus left in this order, regardless of input map order.
_NAMES = {
    "full": "Full 238",
    "continued_full": "Continued Full",
    "decision_weighted": "Decision-weighted",
}


def summarize(episodes):
    """Summarize three independently replayed Dev-200 panels using the compact protocol."""
    if set(episodes) != set(_NAMES):
        raise ValueError("Expected Full 238 and both continuations")
    rows = {arm: episodes[arm] for arm in _NAMES}
    for values in rows.values():
        compact_plan._check_selection(values, compact_plan.DEV_SELECTION_SHA256)
        if any(
            r["split"] != "dev"
            or r["policy"] != "standard"
            or not isfinite(r["reward"])
            or not isfinite(r["cost"])
            for r in values
        ):
            raise ValueError("Expected Standard Dev episodes with finite rewards and costs")

    stats = sft_eval._summarize(rows, tuple(rows))
    for arm, values in rows.items():
        add_slices(stats["arms"][arm], values)
    return {"resamples": sft_eval._DRAWS, "bootstrap_seed": sft_eval._SEED, **stats}


def render(result):
    """Return aggregate outcomes and paired intervals. Admission uses unrounded scores."""
    return "\n\n".join(
        [
            "## Multi-turn behavior on Dev-200",
            (
                "Utility includes failures on all 120 deployment tasks. Success and mean cost "
                "cover all 200 episodes. PDSR counts triplets with three successful decisions. "
                "Recovery covers observable faults. An episode with any format error counts "
                "once, even after a successful retry."
            ),
            _table(
                [
                    "Model",
                    "Utility",
                    "Success",
                    "Mean cost",
                    "PDSR",
                    "Recovery",
                    "Valid refusals / unavailable",
                    "Refusals / answerable",
                    "Format errors",
                ],
                (
                    [
                        label,
                        f"{arm['expected_utility']:.6f}",
                        _rate(arm, "success_rate"),
                        f"{arm['mean_cost']:.2f}",
                        _rate(arm, "pdsr"),
                        _rate(arm, "recovery_rate"),
                        _rate(arm, "abstention_recall"),
                        _rate(arm["skills"], "false_refusal_rate"),
                        _rate(arm["format"], "episode_format_error_rate"),
                    ]
                    for key, label in _NAMES.items()
                    for arm in [result["arms"][key]]
                ),
            ),
            (
                f"Paired 95% bootstrap intervals use {result['resamples']:,} shared draws "
                f"with seed {result['bootstrap_seed']}. Each track is sampled separately and "
                "triplets stay intact. Intervals describe task variation for a single training "
                "seed. Only the contrast against Continued Full isolates the weighting change."
            ),
            _table(
                ["Difference", "Utility", "PDSR", "Success", "Mean cost"],
                (
                    [
                        f"{_NAMES[p['right']]} − {_NAMES[p['left']]}",
                        *_primary(p["delta"], p["ci95"], delta=True),
                    ]
                    for p in result["pairs"]
                ),
            ),
        ]
    )
