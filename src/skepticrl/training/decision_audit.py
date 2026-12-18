"""Post-hoc Full 238 diagnostics for the verified first-decision replay."""

from math import fsum

from ..agents.compact_plan import RISK_LEVELS
from ..evaluation.continuous_risk import TOOLS
from .decision_stats import _cell, _group, summarize
from .grpo_continuous import _stats

_SEED = 20261218
_DRAWS = 10_000
_METRICS = ("greedy", "p_check", "teacher", "net_excess")


def _original(rows):
    # Use raw log probabilities of complete Adaptive+ names, before four-way conditioning.
    nll = -fsum(r["scores"][r["teacher"]] for r in rows)
    return {
        "n": len(rows),
        "teacher_name_nll": nll / len(rows),
        "teacher_name_nll_total": nll,
        "low_1_to_5": _cell([r for r in rows if r["risk"] <= 0.05]),
        "one_percent_teacher_direct": _cell(
            [r for r in rows if r["risk"] == 0.01 and r["teacher"] == "compute"]
        ),
    }


def _response(rows):
    higher = monotone = 0
    pairs = _group(rows, "task_id")
    for group in pairs.values():
        scores = {r["risk"]: r["stats"]["p_check"] for r in group}
        low, mid, high = (scores[k] for k in RISK_LEVELS)
        higher += low < high
        monotone += low < mid < high
    return {"histories": len(pairs), "higher_at_80": higher, "strictly_monotone": monotone}


def _vector(row):
    greedy = int(row["outcome"] in TOOLS[1:])
    teacher = int(row["teacher"] != "compute")
    return greedy, row["stats"]["p_check"], teacher, greedy - teacher


def _page_comparison(train, dev):
    """Compare 1% cohorts with the Dev page mix fixed in both estimates and resamples."""
    import numpy as np

    cohorts = {
        "dev_grid": dev,
        "train_original_clean": [r for r in train if r["natural"]],
        "train_edited": [r for r in train if not r["natural"]],
        "train_grid": train,
    }
    weights = {p: len(s) for p, s in sorted(_group(dev, "pages").items())}
    if not weights:
        raise ValueError("Missing Dev page weights")

    def resample(parts, rng):
        # Draw whole histories independently within each split and page stratum.
        # Each history contributes one 1% row. Use the same draw for all metrics.
        draws = np.zeros((_DRAWS, len(_METRICS)))
        for page, weight in weights.items():
            part = parts[page]
            for start in range(0, _DRAWS, 500):
                batch = draws[start : start + 500]
                indices = rng.integers(0, len(part), size=(len(batch), len(part)))
                batch += weight * part[indices].mean(axis=1)
        return draws / len(dev)

    result, parts, means = {}, {}, {}
    for key, cohort in cohorts.items():
        pages = _group(cohort, "pages")
        if pages.keys() != weights.keys():
            raise ValueError("Missing or unexpected page stratum in 1% comparison")
        parts[key] = {n: np.array(list(map(_vector, pages[n]))) for n in weights}
        means[key] = np.average(
            [part.mean(axis=0) for part in parts[key].values()],
            weights=list(weights.values()),
            axis=0,
        )
        result[key] = {
            "raw": _cell(cohort),
            "by_pages": {str(n): _cell(pages[n]) for n in weights},
            "dev_page_mix": dict(zip(_METRICS, means[key].tolist(), strict=True)),
        }
        if key != "dev_grid":
            rng = np.random.default_rng(_SEED)
            diff = resample(parts["dev_grid"], rng) - resample(parts[key], rng)
            low, high = np.quantile(diff, [0.025, 0.975], axis=0)
            delta = means["dev_grid"] - means[key]
            result[key]["posthoc_fixed_page_bootstrap_95pct"] = {
                metric: {"dev_minus_train": float(d), "lower": float(lo), "upper": float(hi)}
                for metric, d, lo, hi in zip(_METRICS, delta, low, high, strict=True)
            }
    return result


def checked_summary(rows):
    """Keep the original summary intact and publish only aggregate diagnostic results."""
    summary = summarize(rows)
    if rows[0]["scores"] is None or set(summary) != {"train", "validation", "dev"}:
        raise ValueError("Expected all three fully scored splits")
    records = [{**r, "stats": _stats(r["scores"])} for r in rows]
    originals = _group([r for r in records if r["natural"]], "split")
    grids = _group([r for r in records if r["paired"]], "split")
    low = {k: [r for r in v if r["risk"] == 0.01] for k, v in grids.items()}
    audit = {
        "original": {k: _original(v) for k, v in originals.items()},
        "grid": {k: _response(v) for k, v in grids.items()},
        "min_name_mass": min(r["stats"]["mass"] for r in records),
        "bootstrap": {
            "seed": _SEED,
            "draws": _DRAWS,
            "method": "independent_within_split_and_page_fixed_dev_weights_percentile_95",
        },
        "standardized_1pct": _page_comparison(low["train"], low["dev"]),
    }
    return {"summary": summary, "audit": audit}
