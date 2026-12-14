"""Paired estimates for primary page size interventions on the same Dev triplets."""

from collections import Counter
from random import Random
from statistics import fmean

from ..benchmark.pagination import BILLING, PAGE_SIZES
from ..scenario import PAGE_SIZE
from .behavior import behavior_metrics
from .metrics import _groups, _interval, summarize


def primary_progress(trace):
    """Separate finishing the primary from following any cursors on the backup."""
    complete = False
    timing = "none"
    for step in trace:
        obs = step["observation"]
        if not obs.get("handle"):
            continue
        tool = step["action"]["name"]
        if tool == "query_orders" and obs["next_cursor"] is None:
            complete = True
        if tool == "query_replica" and timing == "none":
            timing = "after" if complete else "before"
    return {"primary_complete": complete, "first_replica": timing}


def _unit(group):
    # Each triplet contributes one equally weighted observation in every cell.
    return {
        "primary_complete_rate": fmean(r["primary_complete"] for r in group),
        "replica_after_primary_rate": fmean(r["first_replica"] == "after" for r in group),
        "replica_read_rate": fmean(r["behavior"]["replica_read_rate"] for r in group),
        "verification_rate": fmean(r["behavior"]["verification_rate"] for r in group),
        "success_rate": fmean(r["success"] for r in group),
        "pdsr": int(all(r["success"] for r in group)),
        "mean_cost": fmean(r["cost"] for r in group),
    }


def _contrast(reference, current, draws):
    deltas = []
    for base, variant in zip(reference, current, strict=True):
        left, right = _unit(base), _unit(variant)
        deltas.append({k: right[k] - left[k] for k in left})
    pairs = [
        (a, b)
        for base, variant in zip(reference, current, strict=True)
        for a, b in zip(base, variant, strict=True)
    ]
    flags = [
        (a["behavior"]["replica_read_rate"], b["behavior"]["replica_read_rate"]) for a, b in pairs
    ]
    return {
        "replica_gains": flags.count((False, True)),
        "replica_losses": flags.count((True, False)),
        "changed_actions": sum(a["actions_sha256"] != b["actions_sha256"] for a, b in pairs),
        "delta": {k: fmean(d[k] for d in deltas) for k in deltas[0]},
        "ci95": {
            k: _interval([fmean(deltas[i][k] for i in draw) for draw in draws]) for k in deltas[0]
        },
    }


def page_metrics(arms, *, resamples=1000, seed=42):
    """Pair by identity, never by completion order. Resample entire triplets together."""
    if type(resamples) is not int or resamples < 0 or resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    if set(arms) != {(b, s) for b in BILLING for s in PAGE_SIZES}:
        raise ValueError("Incomplete pagination matrix")
    # Primary cost is the treatment in the per-page comparison.
    keys = (
        "group_id",
        "task_id",
        "fault",
        "risk",
        "op",
        "budget",
        "count_cost",
        "penalty",
        "recoverability",
        "split",
        "track",
        "policy",
    )
    identities = None
    cells, contrasts = {}, {}
    for billing in BILLING:
        groups = {}
        cells[billing], contrasts[billing] = {}, {}
        for size in PAGE_SIZES:
            rows = sorted(arms[billing, size], key=lambda r: r["task_id"])
            ids = [tuple(r[k] for k in keys) for r in rows]
            if identities is None:
                identities = ids
            if ids != identities or any(r["track"] != "paired" for r in rows):
                raise ValueError("Pagination cells must have identical Dev triplets and budgets")
            expected_cost = 2 if billing == "per_page" and size == 50 else 1
            if any(r["primary_cost"] != expected_cost for r in rows):
                raise ValueError("Unexpected price for a complete primary read")
            groups[size] = _groups(rows)
            stats = summarize(rows, resamples=0)
            cells[billing][str(size)] = {
                **{
                    k: stats[k]
                    for k in (
                        "n",
                        "n_groups",
                        "n_success",
                        "success_rate",
                        "pdsr",
                        "mean_cost",
                        "n_correct_abstentions",
                        "n_unrecoverable",
                        "recovery_rate",
                    )
                },
                "behavior": behavior_metrics(rows),
                "primary_complete": sum(r["primary_complete"] for r in rows),
                "first_replica": {
                    key: sum(r["first_replica"] == key for r in rows)
                    for key in ("before", "after", "none")
                },
                "first_move": dict(Counter(r["first_move"] or "none" for r in rows)),
                "format_error_episodes": sum(r["format_errors"] > 0 for r in rows),
                "truncated_episodes": sum(r["truncations"] > 0 for r in rows),
                "mean_completion_tokens": fmean(r["completion_tokens"] for r in rows),
            }
        base = groups[PAGE_SIZE]
        rng = Random(seed)
        draws = [rng.choices(range(len(base)), k=len(base)) for _ in range(resamples)]
        for size in PAGE_SIZES:
            if size != PAGE_SIZE:
                contrasts[billing][str(size)] = _contrast(base, groups[size], draws)
    return {"cells": cells, "vs_100": contrasts, "resamples": resamples, "bootstrap_seed": seed}


def page_interaction(small, large, *, resamples=1000, seed=42):
    """Difference in matched 50 vs 100 effects. One draw shares all four cells."""
    if type(resamples) is not int or resamples < 0 or resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    groups = []
    identities = None
    for arms in (small, large):
        for size in (50, 100):
            rows = arms["matched", size]
            ids = sorted((r["task_id"], r["group_id"], r["fault"]) for r in rows)
            if identities is not None and ids != identities:
                raise ValueError("Model pagination contrasts require identical triplets")
            identities = ids
            groups.append(_groups(rows))
    deltas = []
    for group in zip(*groups, strict=True):
        a, b, c, d = map(_unit, group)
        deltas.append({key: (c[key] - d[key]) - (a[key] - b[key]) for key in a})
    rng = Random(seed)
    draws = [rng.choices(deltas, k=len(deltas)) for _ in range(resamples)]
    return {
        "n_groups": len(deltas),
        "delta": {k: fmean(d[k] for d in deltas) for k in deltas[0]},
        "ci95": {k: _interval([fmean(d[k] for d in draw) for draw in draws]) for k in deltas[0]},
    }


def page_report(result):
    backend = result["backend"]
    lines = [
        f"# Dev Pilot pagination control · {backend}",
        "",
        f"Mock for `{result['model']}` uses the scripted direct policy and synthetic tokens."
        if backend == "mock"
        else f"`{result['model']}` · revision `{result['revision']}` · Standard AB · thinking off.",
        "",
        (
            "Each row uses the same triplets. Verify requires both independent count and primary "
            "freshness receipts. Cost is simulated tool spend."
        ),
        "",
        "| Billing | Page size | Primary complete | Backup read | Count | Freshness | Verify | Cursor error | Success | PDSR | Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for billing, cells in result["cells"].items():
        for size, cell in cells.items():
            counts = cell["behavior"]["counts"]
            rates = [
                counts[k]
                for k in (
                    "replica_read_rate",
                    "count_check_rate",
                    "freshness_check_rate",
                    "verification_rate",
                    "cursor_error_rate",
                )
            ]
            flags = " | ".join(f"{c['numerator']}/{c['denominator']}" for c in rates)
            lines.append(
                f"| {billing} | {size} | {cell['primary_complete']}/{cell['n']} | "
                f"{flags} | {cell['n_success']}/{cell['n']} | "
                f"{cell['pdsr']:.1%} | {cell['mean_cost']:.2f} |"
            )
    lines += [
        "",
        "## First successful backup read relative to primary completion",
        "",
        "Before includes episodes where the primary was never completed. Blocked calls give no receipt.",
        "",
        "| Billing | Page size | Before | After | No backup read |",
        "|---|---:|---:|---:|---:|",
    ]
    for billing, cells in result["cells"].items():
        for size, cell in cells.items():
            t = cell["first_replica"]
            lines.append(f"| {billing} | {size} | {t['before']} | {t['after']} | {t['none']} |")
    lines += [
        "",
        "## Change from 100 rows per primary page",
        "",
        (
            "Each contrast compares identical tasks within one billing rule. Gains and losses "
            "count tasks that gained or lost a backup read. Intervals resample whole triplets."
        ),
        "",
        "| Billing | Page size | Backup rate change | 95% interval | Gains | Losses | Changed actions at 150 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for billing, variants in result["vs_100"].items():
        for size, item in variants.items():
            ci = item["ci95"]["replica_read_rate"]
            interval = f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}] pp" if ci else "skipped"
            drift = item["changed_actions"] if size == "150" else "—"
            lines.append(
                f"| {billing} | {size} | {item['delta']['replica_read_rate'] * 100:+.1f} pp | "
                f"{interval} | {item['replica_gains']} | {item['replica_losses']} | "
                f"{drift} |"
            )
    lines += [
        "",
        (
            "At 50 rows a primary read requires two calls. Matched billing waives the continuation "
            "fee. The extra turn and context still differ. At 150 rows all primary observations "
            "should match 100 rows. Treat differences there as a reproducibility warning."
        ),
        "",
        (
            "These repeated observations cover ten independent Pilot triplets. "
            "An interval can collapse to a point when observed changes are identical. "
            "Keep these results separate from the remaining Dev evaluation."
        ),
    ]
    return "\n".join(lines) + "\n"
