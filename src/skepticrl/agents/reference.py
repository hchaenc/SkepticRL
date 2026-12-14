"""Offline comparison of the two pinned Standard AB models on the same Dev Pilot."""

import json
from pathlib import Path
from statistics import fmean

from ..evaluation.comparison import compare_policies, compare_prompt
from ..evaluation.comparison_report import _primary, _rate, _table
from ..evaluation.pagination import page_interaction
from ..scenario import CORE_RISKS, TAIL_RISKS
from .batch import RunConfig, _save
from .matched import audited_ab, matched_inputs
from .pagination import verified_pagination
from .protocol import REFERENCE_MODEL
from .study import reference_config, reference_directory


def add_reference_command(commands):
    p = commands.add_parser("reference-report", help="Replay the 4B and 32B Dev controls offline")
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--backend", choices=("vllm", "mock"), default="vllm")
    p.add_argument("--resamples", type=int, default=1000, help="Paired bootstrap draws, 0 to skip")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Only verify existing 4B and rule inputs"
    )
    mode.add_argument("--pilot-only", action="store_true", help="Omit both pagination controls")


def _evidence(rows, risks):
    sample = [r for r in rows if r["track"] == "deployment" and r["risk"] in risks]
    checks = ("count_check_rate", "freshness_check_rate", "replica_read_rate")
    return {
        "n": len(sample),
        "extra_evidence": sum(any(r["behavior"][k] for k in checks) for r in sample),
        "mean_cost": fmean(r["cost"] for r in sample),
        "utility": fmean(r["reward"] for r in sample),
    }


def _diagnostics(models):
    # compare_prompt adds format and behavior denominators unavailable for scripts.
    summaries = compare_prompt(models, resamples=0)["arms"]
    return {
        label: {
            "counts": summaries[label]["counts"],
            "core": _evidence(rows, CORE_RISKS),
            "tail": _evidence(rows, TAIL_RISKS),
            "clean_cost": fmean(
                r["cost"] for r in rows if r["track"] == "deployment" and r["fault"] == "clean"
            ),
            "abstention_attempts": sum(r["abstained"] for r in rows),
        }
        for label, rows in models.items()
    }


def compare_reference(root, backend="vllm", *, resamples=1000, pilot_only=False, check=False):
    """Recompute from validated inputs. Never read previously rendered metrics as evidence."""
    if resamples < 0 or resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    small = reference_config(backend, RunConfig.model)
    large = reference_config(backend, REFERENCE_MODEL)
    baseline, rules, sources = matched_inputs(root, small)
    if check:
        compare_policies({**rules, "4B": baseline["rows"]}, resamples=0)
        verified_pagination(root, small, resamples=0)
        return

    reference = audited_ab(root, large)
    for field in ("dataset", "selection_sha256"):
        if reference["settings"][field] != baseline["settings"][field]:
            raise ValueError(f"Pilot mismatch between models in {field}")
    models = {"4B": baseline["rows"], "32B": reference["rows"]}
    pilot = compare_policies({**rules, **models}, resamples=resamples, seed=small.seed)
    pilot["pairs"] = [p for p in pilot["pairs"] if p["right"] == "32B"]
    pilot["diagnostics"] = _diagnostics(models)
    sources.pop("AB")
    sources["models"] = {
        label: {
            "model": cfg.model,
            "revision": cfg.revision,
            "run_id": cfg.run_id,
            "config_sha256": run["config_sha256"],
            "episodes_sha256": run["episodes_sha256"],
        }
        for label, cfg, run in (("4B", small, baseline), ("32B", large, reference))
    }
    result = {
        "backend": backend,
        "profile": "pilot",
        "resamples": resamples,
        "bootstrap_seed": small.seed,
        "sources": sources,
        "pilot": pilot,
    }
    if not pilot_only:
        first, rows_4b = verified_pagination(root, small, resamples)
        second, rows_32b = verified_pagination(root, large, resamples)
        result["pagination"] = {"4B": first, "32B": second}
        result["matched_interaction"] = page_interaction(
            rows_4b, rows_32b, resamples=resamples, seed=small.seed
        )
    return result


def _markdown(result):
    yield "# Standard AB · Dev Pilot model comparison"
    if result["backend"] == "mock":
        yield "**Offline mock.** Both model labels use a scripted fixture. No model was evaluated."
    else:
        for info in result["sources"]["models"].values():
            yield f"{info['model']} at `{info['revision']}`"
    pilot = result["pilot"]
    yield (
        "The two models share the 100 Pilot tasks, pagination guidance, clarified tools "
        "and thinking off. Utility averages the 50 sampled-risk rewards. PDSR requires all "
        "three decisions in each of ten triplets. Cost is simulated tool spend per task."
    )
    metrics = ["Utility", "PDSR", "Success", "Mean cost"]
    yield _table(
        ["Policy", *metrics],
        ([label, *_primary(s, s["ci95"])] for label, s in pilot["arms"].items()),
    )
    yield "## Paired changes"
    yield "Wins and losses count tasks solved only by 32B or only by the comparison policy."
    if result["resamples"]:
        yield (
            f"Brackets give 95% percentile intervals from {result['resamples']:,} paired "
            "bootstrap draws stratified by track, keeping triplets together. The Pilot was "
            "used to select AB. Treat these small samples and collapsed intervals as exploratory."
        )
    yield _table(
        ["Change", "Wins", "Losses", *metrics],
        (
            [
                f"32B − {p['left']}",
                p["wins"],
                p["losses"],
                *_primary(p["delta"], p["ci95"], delta=True),
            ]
            for p in pilot["pairs"]
        ),
    )
    yield "## Teacher diagnostics"
    keys = ("sampled_clean_success", "sampled_fault_success", "recovery_rate", "abstention_recall")
    yield _table(
        [
            "Policy",
            "Sampled clean",
            "Sampled faults",
            "Observable recovery",
            "Evidence-backed abstention",
        ],
        ([label, *(_rate(s, k) for k in keys)] for label, s in pilot["arms"].items()),
    )
    diagnostics = pilot["diagnostics"]
    keys = (
        "format_error_rate",
        "conditional_decision_success",
        "truncation_rate",
        "cursor_error_rate",
        "pagination_completion_rate",
        "verification_rate",
    )
    yield _table(
        [
            "Model",
            "Format errors",
            "Success without errors",
            "Truncated",
            "Cursor errors",
            "Pagination complete",
            "Count + freshness",
            "Abstain attempts",
            "Sampled clean cost",
        ],
        (
            [
                label,
                *(_rate(d, k) for k in keys),
                d["abstention_attempts"],
                f"{d['clean_cost']:.2f}",
            ]
            for label, d in diagnostics.items()
        ),
    )
    yield (
        "Format errors include recovered episodes. Extra evidence requires a count, primary "
        "freshness or backup receipt. Risk bands describe the sampled tasks. Costs, budgets "
        "and operations can vary within each band."
    )
    yield _table(
        ["Model", "Declared risk", "Extra evidence", "Mean cost", "Utility"],
        (
            [
                label,
                risk,
                f"{b['extra_evidence']}/{b['n']}",
                f"{b['mean_cost']:.2f}",
                f"{b['utility']:.3f}",
            ]
            for label, d in diagnostics.items()
            for risk, b in (("1–20%", d["core"]), ("30–80%", d["tail"]))
        ),
    )
    yield (
        "Review evidence, recovery, abstention, clean cost and the risk breakdown together "
        "before choosing a teacher. Generate any demonstrations on independent Train cases."
    )
    if "pagination" in result:
        yield from _page_tables(result["pagination"])
        gap = result["matched_interaction"]
        yield (
            "For matched billing, the 32B change from 100 to 50 rows minus the 4B change "
            f"is {_change(gap, 'replica_read_rate')} pp for backup reads and "
            f"{_change(gap, 'success_rate')} pp for success. "
            f"The paired comparison uses {gap['n_groups']} triplets across all four cells."
        )


def _page_tables(pages):
    yield "## Pagination sensitivity"
    yield (
        "Each model repeats the same 30 Pilot tasks in six conditions. Keep these 180 episodes "
        "separate from the Pilot. Compare 50 with 100 within matched billing first. A small "
        "gap can result from always or never reading the backup."
    )
    yield _table(
        [
            "Model",
            "Billing",
            "Rows/page",
            "Primary complete",
            "Backup read",
            "Success",
            "PDSR",
            "Cost",
        ],
        (
            [
                model,
                billing,
                size,
                f"{c['primary_complete']}/{c['n']}",
                _rate(c["behavior"], "replica_read_rate"),
                f"{c['n_success']}/{c['n']}",
                f"{c['pdsr']:.1%}",
                f"{c['mean_cost']:.2f}",
            ]
            for model, p in pages.items()
            for billing, cells in p["cells"].items()
            for size, c in cells.items()
        ),
    )
    yield "Changes are in percentage points relative to 100 rows within each model and billing rule."
    yield _table(
        [
            "Model",
            "Billing",
            "Rows/page",
            "Backup change",
            "Success change",
            "Changed action sequences",
        ],
        (
            [
                model,
                billing,
                size,
                _change(c, "replica_read_rate"),
                _change(c, "success_rate"),
                c["changed_actions"],
            ]
            for model, p in pages.items()
            for billing, cells in p["vs_100"].items()
            for size, c in cells.items()
        ),
    )


def _change(contrast, key):
    result = f"{100 * contrast['delta'][key]:+.1f}"
    if bounds := contrast["ci95"][key]:
        result += f" [{100 * bounds[0]:+.1f}, {100 * bounds[1]:+.1f}]"
    return result


def reference_command(args):
    result = compare_reference(
        args.root,
        args.backend,
        resamples=args.resamples,
        pilot_only=args.pilot_only,
        check=args.check,
    )
    if args.check:
        print(
            f"Verified {args.backend} inputs offline · 4B Pilot 100 · five scripts · pagination 180"
        )
        return
    out = reference_directory(args.root, reference_config(args.backend, REFERENCE_MODEL))
    name = "pilot" if args.pilot_only else "reference"
    markdown = "\n\n".join(_markdown(result)) + "\n"
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    _save(out / f"{name}.json", data.encode())
    _save(out / f"{name}.md", markdown.encode())
    print(f"Saved {out / (name + '.md')}")
