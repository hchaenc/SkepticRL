"""Aggregate paired outcomes for the five policies fixed before the ID Test run."""

from itertools import combinations
from math import isfinite
from random import Random

from ..agents import compact_risk, sft_eval
from ..agents.compact_plan import RISK_LEVELS
from ..training.decision_plan import ORIGINAL_TEST
from .compact_report import _risk, add_slices
from .comparison_report import _primary, _rate, _table
from .metrics import _interval
from .skill_report import _fraction, _observed

_LABELS = dict(
    zip(
        ORIGINAL_TEST,
        ("Base", "Full 238", "Selective 238", "Paired GRPO step 3", "Adaptive+"),
        strict=True,
    )
)
_LEVELS = ("checked_low", "checked_middle", "checked_high")
_GAP = "high_minus_low"


def _validate(episodes, decisions):
    if set(episodes) != set(ORIGINAL_TEST) or set(decisions) != set(ORIGINAL_TEST):
        raise ValueError("Expected the five locked policies in both panels")
    ids = [r["task_id"] for r in episodes["base"]]
    first = decisions["base"]
    histories = [row["task_id"] for row in first[::3]]
    if not histories or not all(histories) or len(set(histories)) != len(histories):
        raise ValueError("Expected distinct risk histories")
    order = [(key, level) for key in histories for level in RISK_LEVELS]
    for name in ORIGINAL_TEST:
        rows = episodes[name]
        if [r["task_id"] for r in rows] != ids:
            raise ValueError("Mismatched episode order")
        policy = "adaptive_plus" if name == "adaptive_plus" else "standard"
        if any(
            r["policy"] != policy or not isfinite(r["reward"]) or not isfinite(r["cost"])
            for r in rows
        ):
            raise ValueError("Expected Standard models and Adaptive+ with finite costs and rewards")
        if [(r["task_id"], r["failure_rate"]) for r in decisions[name]] != order:
            raise ValueError("Expected identical histories in 1%, 10%, 80% order across policies")


def _risk_comparison(decisions):
    # risk_summary also validates outcomes and keeps invalid responses in the denominator.
    panels = {name: compact_risk.risk_summary(decisions[name]) for name in ORIGINAL_TEST}
    n = panels["base"]["tasks"]
    columns = {
        name: [[r["checked"] for r in decisions[name][i::3]] for i in range(3)]
        for name in ORIGINAL_TEST
    }
    keys = (*_LEVELS, _GAP)
    samples = {name: {key: [] for key in keys} for name in ORIGINAL_TEST}
    rng = Random(sft_eval._SEED)
    # A single draw of whole histories applies to all three levels and all five policies.
    for _ in range(sft_eval._DRAWS):
        draw = rng.choices(range(n), k=n)
        for name, values in columns.items():
            counts = [sum(map(col.__getitem__, draw)) for col in values]
            for key, count in zip(keys, (*counts, counts[2] - counts[0]), strict=True):
                samples[name][key].append(count / n)

    for name, panel in panels.items():
        for key, point in zip(_LEVELS, panel["by_risk"], strict=True):
            panel[key] = point["rate"]
        panel["intervals"] = {k: _interval(v) for k, v in samples[name].items()}

    pairs = []
    for left, right in combinations(ORIGINAL_TEST, 2):
        delta = {k: panels[right][k] - panels[left][k] for k in keys}
        intervals = {
            key: _interval(
                [b - a for a, b in zip(samples[left][key], samples[right][key], strict=True)]
            )
            for key in keys
        }
        pairs.append({"left": left, "right": right, "delta": delta, "ci95": intervals})
    return panels, pairs


def summarize(episodes, decisions):
    """Inputs are already replayed. Keep the intervention separate from calibrated utility."""
    _validate(episodes, decisions)
    risk, risk_pairs = _risk_comparison(decisions)
    # Canonical order fixes the signs even when reading dictionaries from sorted JSON.
    rows = {name: episodes[name] for name in ORIGINAL_TEST}
    stats = sft_eval._summarize(rows, ORIGINAL_TEST[:-1])
    for name, values in rows.items():
        add_slices(stats["arms"][name], values)
    return {
        "resamples": sft_eval._DRAWS,
        "bootstrap_seed": sft_eval._SEED,
        "risk": risk,
        "risk_pairs": risk_pairs,
        **stats,
    }


def _change(pair, key, *, pp=False):
    x = pair["delta"][key]
    lo, hi = pair["ci95"][key]
    if pp:
        return f"{100 * x:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    return f"{x:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def _label(pair):
    return f"{_LABELS[pair['right']]} − {_LABELS[pair['left']]}"


def _counts(summary):
    low, high = (summary["risk_bands"][key] for key in ("low", "high"))
    return [
        _rate(summary, "success_rate"),
        _rate(summary, "sampled_clean_success"),
        _rate(summary, "sampled_fault_success"),
        f"{summary['sampled_mean_cost']:.2f}",
        f"{low['mean_cost']:.2f}" if low["n"] else "—",
        *(f"{band['checked']}/{band['n']}" if band["n"] else "—" for band in (low, high)),
    ]


def _skill_cells(summary):
    skills = summary["skills"]
    return [
        *(_fraction(summary["triplet_counts"][k]) for k in ("clean", "recovery", "refusal")),
        _rate(summary, "pdsr"),
        _rate(summary, "recovery_rate"),
        _rate(summary, "abstention_recall"),
        _rate(skills, "false_refusal_rate"),
        _rate(summary["format"], "episode_format_error_rate") if "format" in summary else "—",
    ]


def markdown(result):
    """Publish counts and paired intervals without copying identifiers or per-task outputs."""
    arms = result["arms"]
    base = arms["base"]
    grpo = next(p for p in result["pairs"] if (p["left"], p["right"]) == ("full", "paired_step_3"))
    title = "ID Test" if result["profile"] == "test" else "SMOKE · pipeline check only"
    faults = base["counts"]["sampled_fault_success"]["denominator"]
    mode = "HF greedy" if result["backend"] == "hf" else "MOCK · scripted fixture only"
    lines = [
        f"# {title} · {mode}",
        (
            f"**{_label(grpo)} utility** · {_change(grpo, 'expected_utility')}. "
            "Positive values favor GRPO. Full 238 is the primary model."
        ),
        (
            f"Each policy faced the same {base['n']:,} tasks. "
            f"Utility averages all rewards on the {base['n_deployment']:,} sampled deployment tasks "
            f"including failures. Actual faults occurred in {faults:,} of those tasks. "
            "Success and mean tool cost cover all tracks. PDSR requires success on every "
            "member of a matched triplet."
        ),
        (
            f"Brackets show 95% bootstrap intervals from {result['resamples']:,} draws "
            f"with seed {result['bootstrap_seed']}. Each track is sampled separately, "
            "keeping triplets intact and sharing draws across policies. Intervals reflect "
            "task variation with fixed models. Rate differences are in percentage points (pp)."
        ),
        _table(
            ["Policy", "Utility", "PDSR", "Success", "Mean tool cost"],
            ([_LABELS[k], *_primary(arms[k], arms[k]["ci95"])] for k in ORIGINAL_TEST),
        ),
        "## Paired episode differences",
        "Adaptive+ minus model is the utility gap. A positive gap favors the rule.",
        _table(
            ["Difference", "Utility", "PDSR (pp)", "Success (pp)", "Mean tool cost"],
            (
                [
                    _label(p),
                    _change(p, "expected_utility"),
                    _change(p, "pdsr", pp=True),
                    _change(p, "success_rate", pp=True),
                    _change(p, "mean_cost"),
                ]
                for p in result["pairs"]
            ),
        ),
        "## Deployment behavior",
        (
            "Low and high risk span 1–5% and 30–80%. A check requires a valid count, "
            "primary timestamp or backup page at any turn. Dashes indicate no opportunity."
        ),
        _table(
            [
                "Policy",
                "Success across tracks",
                "Sampled clean",
                "Sampled fault",
                "Sampled cost",
                "Low cost",
                "Low checked",
                "High checked",
            ],
            ([_LABELS[k], *_counts(arms[k])] for k in ORIGINAL_TEST),
        ),
        "## Skills across tracks",
        (
            "The first three counts separate the members of matched triplets. The next two "
            "measure complete triplet success and recovery on observable faults. The final "
            "three counts cover all tracks. Format errors count affected episodes."
        ),
        _table(
            [
                "Policy",
                "Clean",
                "Recovery",
                "Refusal",
                "All three",
                "Observable recovery",
                "Valid refusal / unavailable",
                "Refusal / answerable",
                "Format errors",
            ],
            ([_LABELS[k], *_skill_cells(arms[k])] for k in ORIGINAL_TEST),
        ),
        _table(
            [
                "Policy",
                "Evidence attempted",
                "Receipt",
                "Count",
                "Timestamp",
                "Backup",
                "Unfinished / paginated backup",
            ],
            (
                [
                    _LABELS[k],
                    *(
                        _observed(arms[k]["skills"]["counts"][metric])
                        for metric in (
                            "extra_evidence_attempt_rate",
                            "extra_evidence_rate",
                            "count_check_rate",
                            "freshness_check_rate",
                            "replica_read_rate",
                            "unfinished_replica_rate",
                        )
                    ),
                ]
                for k in ORIGINAL_TEST
            ),
        ),
        (
            "Interpret a lower unfinished rate as improved paging only if backup coverage "
            "holds up. The JSON includes paired model skill intervals and the comparison "
            "on common paginated backup opportunities."
        ),
        f"## Risk intervention on {result['risk']['base']['tasks']:,} paired histories",
        (
            "Only the stated risk changes after the same clean primary scan. The next "
            "action must obtain evidence to count as a check. Invalid actions stay in the "
            "denominator. High only and low only compare the two endpoints. These choices "
            "do not enter utility. Resampling keeps all three levels and five policies together."
        ),
        _table(
            [
                "Policy",
                "1%",
                "10%",
                "80%",
                "80% − 1% (pp)",
                "95% interval (pp)",
                "High only",
                "Low only",
            ],
            (_risk(_LABELS[k], result["risk"][k]) for k in ORIGINAL_TEST),
        ),
        _table(
            ["Difference (pp)", "1%", "10%", "80%", "Change in endpoint gap"],
            (
                [_label(p), *(_change(p, k, pp=True) for k in (*_LEVELS, _GAP))]
                for p in result["risk_pairs"]
            ),
        ),
        "### Next actions by stated risk",
        (
            "Direct means a valid compute call. Other and invalid actions remain separate. "
            "Each row covers the complete set of eligible histories."
        ),
        _table(
            ["Policy", "Risk", "Direct", "Count", "Timestamp", "Backup", "Other", "Invalid"],
            (
                [
                    _LABELS[name],
                    f"{point['failure_rate']:.0%}",
                    *(
                        point["counts"].get(k, 0)
                        for k in (
                            "compute",
                            "count_orders",
                            "get_metadata",
                            "query_replica",
                            "other",
                            "invalid",
                        )
                    ),
                ]
                for name in ORIGINAL_TEST
                for point in result["risk"][name]["by_risk"]
            ),
        ),
        f"Run digest `{result['complete_sha256']}`",
    ]
    return "\n\n".join(lines) + "\n"
