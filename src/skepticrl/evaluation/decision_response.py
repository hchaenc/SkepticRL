"""Matched first decisions on original SFT prefixes and clean Dev risk triplets."""

from random import Random
from statistics import fmean

from ..agents.compact_plan import RISK_LEVELS
from ..agents.compact_risk import risk_summary
from ..scenario import RISK_GRID
from ..training.decision_stats import _cell, _group
from ..training.grpo_continuous import _stats
from .comparison_report import _table
from .continuous_risk import TOOLS
from .grpo_targets import N
from .metrics import _interval
from .risk_response import RESAMPLES, SEED

_ARMS = ("full", "continued_full", "decision_weighted")
_PAIRS = (
    ("decision_weighted", "continued_full"),
    ("decision_weighted", "full"),
    ("continued_full", "full"),
)
_PRETTY = dict(zip(_ARMS, ("Full 238", "Continued Full", "Weighted")))
_LEVELS = ("low", "middle", "high")


def _metadata(rows):
    return [{k: v for k, v in r.items() if k not in ("scores", "outcome")} for r in rows]


def _validate(reference, revisited):
    """The caller binds rows to the replayed request hashes and revisits to the schedule."""
    splits = _group(reference, "split")
    if {key: len(rs) for key, rs in splits.items()} != {
        "train": 1291,
        "validation": 67,
        "dev": N * 3,
    }:
        raise ValueError("Incomplete decision cohorts")
    for r in reference:
        original = r["split"] != "dev"
        if (
            not isinstance(r["task_id"], str)
            or not r["task_id"]
            or r["natural"] is not original
            or r["risk"] not in RISK_GRID
            or r["teacher"] not in TOOLS[:3]
            or type(r["pages"]) is not int
            or r["pages"] <= 0
            or (original and r["risk"] != r["source_risk"])
            or (not original and (r["paired"] is not True or r["clean"] is not True))
        ):
            raise ValueError("Invalid original or paired decision metadata")
    dev = splits["dev"]
    for i in range(0, len(dev), 3):
        triple = dev[i : i + 3]
        if (
            len({(r["task_id"], r["pages"]) for r in triple}) != 1
            or tuple(r["risk"] for r in triple) != RISK_LEVELS
        ):
            raise ValueError("Expected ordered 1%, 10%, 80% histories")
    if len({r["task_id"] for r in reference}) != 1291 + 67 + N:
        raise ValueError("Duplicate first-decision histories")
    train = {r["task_id"] for r in splits["train"]}
    low = {r["task_id"] for r in splits["train"] if r["risk"] == 0.01}
    if (
        len(revisited) != 546
        or not revisited <= train
        or len(low) != 111
        or len(low & revisited) != 51
        or sum(r["risk"] == 0.01 for r in splits["validation"]) != 7
    ):
        raise ValueError("Unexpected first-decision or revisit coverage")


def _subsets(splits, revisited):
    train, validation = splits["train"], splits["validation"]
    low = [r for r in train if r["risk"] == 0.01]
    return {
        "train": train,
        "train_1pct": low,
        "revisited_1pct": [r for r in low if r["task_id"] in revisited],
        "not_revisited_1pct": [r for r in low if r["task_id"] not in revisited],
        "validation": validation,
        "validation_1pct": [r for r in validation if r["risk"] == 0.01],
    }


def _fit(rows):
    return {
        **_cell(rows),
        "teacher_name_nll": fmean(-r["scores"][r["teacher"]] for r in rows),
    }


def _correct(row):
    outcome = row["outcome"]
    return outcome in TOOLS and (outcome == "compute") == (row["teacher"] == "compute")


def _changes(candidate, reference):
    # Moving from an incorrect decision to an invalid one never counts as a correction.
    delta = [_correct(c) - _correct(r) for c, r in zip(candidate, reference, strict=True)]
    return {"corrected": delta.count(1), "new_errors": delta.count(-1)}


def _flips(before, after):
    pairs = [(a["outcome"], b["outcome"]) for a, b in zip(before, after, strict=True)]
    return {
        "direct_to_check": sum(a == "compute" and b in TOOLS[1:] for a, b in pairs),
        "check_to_direct": sum(a in TOOLS[1:] and b == "compute" for a, b in pairs),
        "invalid_or_other": sum(a not in TOOLS or b not in TOOLS for a, b in pairs),
    }


def _columns(triples):
    columns = {}
    for level, rows in zip(_LEVELS, triples, strict=True):
        columns[f"checked_{level}"] = [r["outcome"] in TOOLS[1:] for r in rows]
        for metric in ("p_check", "log_odds"):
            columns[f"{metric}_{level}"] = [r["stats"][metric] for r in rows]
    # Match the compact greedy endpoint delta using integer paired differences.
    columns["greedy_gap"] = [
        hi - lo for lo, hi in zip(columns["checked_low"], columns["checked_high"], strict=True)
    ]
    return columns


def _means(columns, draw):
    # Match decision_stats: subtract the two means, including at the strict Full threshold.
    means = {k: fmean(v[i] for i in draw) for k, v in columns.items()}
    lo, mid, hi = (means[f"log_odds_{level}"] for level in _LEVELS)
    return {
        **means,
        "log_odds_gap": hi - lo,
        "midpoint": (lo + hi) / 2,
        "low_to_middle": mid - lo,
        "middle_to_high": hi - mid,
    }


def _bootstrap(columns):
    """One sequence of whole-history draws shared by all policies and levels."""
    rng = Random(SEED)
    estimates = {arm: _means(cols, range(N)) for arm, cols in columns.items()}
    samples = {arm: {k: [] for k in metrics} for arm, metrics in estimates.items()}
    for _ in range(RESAMPLES):
        indices = rng.choices(range(N), k=N)
        for arm, cols in columns.items():
            for k, value in _means(cols, indices).items():
                samples[arm][k].append(value)
    return estimates, samples


def analyze(rows_by_arm, revisited_ids):
    """Input rows are ordered, replayed decisions. Only aggregates leave this function."""
    if set(rows_by_arm) != set(_ARMS):
        raise ValueError("Full and both step-48 arms required")
    reference = _metadata(rows_by_arm["full"])
    _validate(reference, revisited_ids)
    groups, levels = {}, {}
    for arm in _ARMS:
        rows = rows_by_arm[arm]
        if _metadata(rows) != reference:
            raise ValueError("Decision labels or order differ between arms")
        if any(r["outcome"] not in (*TOOLS, "invalid", "other") for r in rows):
            raise ValueError("Expected greedy outcomes on all inputs")
        splits = _group([{**r, "stats": _stats(r["scores"])} for r in rows], "split")
        groups[arm] = _subsets(splits, revisited_ids)
        levels[arm] = [splits["dev"][i::3] for i in range(3)]

    estimates, samples = _bootstrap({arm: _columns(levels[arm]) for arm in _ARMS})
    fit, risk = {}, {}
    for arm in _ARMS:
        fit[arm] = {key: _fit(rs) for key, rs in groups[arm].items()}
        for split in ("train", "validation"):
            fit[arm][split]["by_risk"] = {
                str(level): _fit(subset)
                for level, subset in _group(groups[arm][split], "risk").items()
            }
        panel = risk_summary(
            {
                "task_id": r["task_id"],
                "failure_rate": r["risk"],
                "outcome": r["outcome"],
                "checked": r["outcome"] in TOOLS[1:],
            }
            for rs in levels[arm]
            for r in rs
        )
        risk[arm] = {
            **panel,
            **estimates[arm],
            "intervals": {k: _interval(v) for k, v in samples[arm].items()},
            "flips": _flips(levels[arm][0], levels[arm][2]),
        }

    contrasts = []
    for right, left in _PAIRS:
        contrasts.append(
            {
                "left": left,
                "right": right,
                "fit": {k: _changes(rs, groups[left][k]) for k, rs in groups[right].items()},
                "flips": {
                    k: _flips(a, b)
                    for k, a, b in zip(_LEVELS, levels[left], levels[right], strict=True)
                },
                "delta": {k: v - estimates[left][k] for k, v in estimates[right].items()},
                "ci95": {
                    k: _interval([b - a for a, b in zip(samples[left][k], vals, strict=True)])
                    for k, vals in samples[right].items()
                },
            }
        )
    return {"fit": fit, "risk": risk, "contrasts": contrasts}


def _estimate(values, intervals, key):
    pct = key.startswith(("p_check_", "checked_", "greedy_"))
    v, lo, hi = (f"{x * 100:+.1f}" if pct else f"{x:+.4f}" for x in (values[key], *intervals[key]))
    return f"{v} [{lo}, {hi}]"


def _contrast(pair):
    return f"{_PRETTY[pair['right']]} − {_PRETTY[pair['left']]}"


def _fit_table(fit, cohorts):
    rows = []
    for key, title in cohorts.items():
        for arm in _ARMS:
            c = fit[arm][key]
            rows.append(
                [
                    title,
                    _PRETTY[arm],
                    c["n"],
                    c["teacher_checked"],
                    c["checked"],
                    c["extra"],
                    c["missed"],
                    f"{c['invalid']} / {c['other']}",
                    c["binary_match"],
                    c["exact_match"],
                    f"{c['teacher_name_nll']:.4f}",
                    f"{c['mean_p_check']:.2%}",
                ]
            )
    return _table(
        [
            "Cohort",
            "Model",
            "N",
            "Teacher checks",
            "Checks",
            "Extra",
            "Missed",
            "Invalid / other",
            "Same route",
            "Same tool",
            "Name NLL",
            "P(check)",
        ],
        rows,
    )


def _risk_tables(risk):
    rates, changes = [], []
    for arm in _ARMS:
        panel = risk[arm]
        for level, point in zip(_LEVELS, panel["by_risk"], strict=True):
            counts = point["counts"]
            rates.append(
                [
                    _PRETTY[arm],
                    f"{point['failure_rate']:.0%}",
                    f"{point['checked']} ({point['rate']:.1%})",
                    counts.get("compute", 0),
                    counts.get("invalid", 0),
                    counts.get("other", 0),
                    f"{panel['p_check_' + level]:.2%}",
                    f"{panel['log_odds_' + level]:+.4f}",
                ]
            )
        changes.append(
            [
                _PRETTY[arm],
                f"{panel['midpoint']:+.4f}",
                f"{panel['low_to_middle']:+.4f}",
                f"{panel['middle_to_high']:+.4f}",
                _estimate(panel, panel["intervals"], "log_odds_gap"),
                _estimate(panel, panel["intervals"], "greedy_gap"),
                panel["flips"]["direct_to_check"],
                panel["flips"]["check_to_direct"],
            ]
        )
    return [
        _table(
            ["Model", "Risk", "Checks", "Direct", "Invalid", "Other", "P(check)", "Mean L"], rates
        ),
        _table(
            [
                "Model",
                "Midpoint",
                "L 10% − 1%",
                "L 80% − 10%",
                "G [95% CI]",
                "Greedy gap (pp) [95% CI]",
                "Direct → check",
                "Check → direct",
            ],
            changes,
        ),
    ]


def _pair_tables(pairs):
    rates, changes = [], []
    keys = ("midpoint", "low_to_middle", "middle_to_high", "log_odds_gap", "greedy_gap")
    for p in pairs:
        for level, value in zip(_LEVELS, RISK_LEVELS, strict=True):
            estimates = [
                _estimate(p["delta"], p["ci95"], f"{k}_{level}")
                for k in ("checked", "p_check", "log_odds")
            ]
            rates.append(
                [
                    _contrast(p),
                    f"{value:.0%}",
                    *estimates,
                    p["flips"][level]["direct_to_check"],
                    p["flips"][level]["check_to_direct"],
                ]
            )
        changes.append([_contrast(p), *(_estimate(p["delta"], p["ci95"], k) for k in keys)])
    return [
        _table(
            [
                "Contrast",
                "Risk",
                "Checks (pp)",
                "P(check) (pp)",
                "Mean L",
                "Direct → check",
                "Check → direct",
            ],
            rates,
        ),
        _table(
            ["Contrast", "Midpoint", "L 10% − 1%", "L 80% − 10%", "G", "Greedy gap (pp)"], changes
        ),
    ]


def render(result):
    """Markdown for the fit and paired risk portions of a verified report."""
    fit, risk, pairs = result["fit"], result["risk"], result["contrasts"]
    cohorts = {
        "train": "Train",
        "train_1pct": "Train 1%",
        "revisited_1pct": "↳ revisited",
        "not_revisited_1pct": "↳ remaining",
        "validation": "Validation",
        "validation_1pct": "Validation 1%",
    }
    lines = [
        "## Original first decisions",
        (
            "Adaptive+ supplies the target. NLL uses the raw probability of its complete tool name. "
            "P(check) conditions on the four tool names. Full saw both Train subsets in SFT. "
            "Only the revisited subset was seen again during continuation."
        ),
        _fit_table(fit, cohorts),
        "Paired route corrections / new route errors. Invalid and other outputs earn no match.",
        _table(
            ["Contrast", *cohorts.values()],
            (
                [
                    _contrast(p),
                    *(f"{p['fit'][k]['corrected']} / {p['fit'][k]['new_errors']}" for k in cohorts),
                ]
                for p in pairs
            ),
        ),
        "## Risk response on 349 paired Dev histories",
        (
            "Each check requires a valid receipt. P(check) and L (log odds of checking versus "
            "compute) use all four scored tool names independently of the greedy outcome. "
            "G is mean L at 80% minus mean L at 1%. The midpoint averages these two endpoint "
            "means. Flips count valid actions from 1% to 80%."
        ),
        *_risk_tables(risk),
        "### Paired changes",
        (
            "Flips run from the subtracted model to the compared model. Rate differences use "
            "percentage points. Paired 95% intervals resample 349 whole histories 1,000 times "
            "with seed 42 and common draws for all arms and levels. Intervals describe history "
            "variation for a single training seed."
        ),
        *_pair_tables(pairs),
    ]
    return "\n\n".join(lines) + "\n"
