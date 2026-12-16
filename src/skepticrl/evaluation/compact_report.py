"""Aggregate-only summaries for the compact HF study."""

from statistics import fmean

from ..grader import Outcome
from .comparison_report import _rate, _table
from .skills import _RECEIPTS


def add_slices(summary, rows):
    sampled = [r for r in rows if r["track"] == "deployment"]
    summary["risk_bands"] = {}
    for name, lo, hi in (("low", 0.01, 0.05), ("middle", 0.075, 0.20), ("high", 0.30, 0.80)):
        band = [r for r in sampled if lo <= r["risk"] <= hi]
        summary["risk_bands"][name] = {
            "n": len(band),
            "checked": sum(any(r["behavior"][k] for k in _RECEIPTS) for r in band),
            "success": sum(r["success"] for r in band),
            "mean_cost": fmean(r["cost"] for r in band) if band else None,
        }
    summary["premature_refusals"] = sum(r["outcome"] == Outcome.PREMATURE for r in rows)
    observed = [r for r in rows if r["track"] == "observable"]
    summary["observable"] = {}
    for fault in ("clean", "duplicates", "conflict"):
        group = [r for r in observed if r["fault"] == fault]
        summary["observable"][fault] = {
            "success": sum(r["success"] for r in group),
            "n": len(group),
        }


def _results(arm, summary):
    low = summary["risk_bands"]["low"]
    high = summary["risk_bands"]["high"]
    return [
        arm,
        _rate(summary, "success_rate"),
        f"{summary['expected_utility']:.3f}",
        f"{summary['sampled_mean_cost']:.2f}",
        f"{low['mean_cost']:.2f}" if low["n"] else "—",
        f"{high['checked']}/{high['n']}" if high["n"] else "—",
        _rate(summary, "pdsr"),
        _rate(summary, "abstention_recall"),
        _rate(summary["skills"], "false_refusal_rate"),
        summary["premature_refusals"],
    ]


def _risk(arm, panel):
    return [
        arm,
        *(f"{r['checked']}/{panel['tasks']} ({r['rate']:.1%})" for r in panel["by_risk"]),
        f"{panel['high_minus_low'] * 100:+.1f}",
        f"[{panel['ci95'][0] * 100:+.1f}, {panel['ci95'][1] * 100:+.1f}]",
        panel["high_only"],
        panel["low_only"],
    ]


def markdown(result):
    arms = result["arms"]
    sample = arms["base"]
    kind = "MOCK · scripted rehearsal only" if result["backend"] == "mock" else "HF · greedy"
    scope = "SMOKE · pipeline check only" if result["profile"] == "smoke" else "Dev-200"
    lines = [
        f"# {scope} · {kind}",
        (
            "Standard AB, thinking off. Adaptive+ is replayed on the same tasks. "
            "This development diagnostic cannot certify GRPO readiness."
        ),
        (
            f"Utility and sampled cost include failures on {sample['n_deployment']} risk-sampled tasks "
            f"({sample['counts']['sampled_fault_success']['denominator']} actual faults). "
            "Low and high bands cover 1–5% and 30–80% respectively. Extra evidence requires "
            "a count, primary timestamp or replica receipt. PDSR requires a complete successful triplet."
        ),
        _table(
            [
                "Policy",
                "Success",
                "Utility",
                "Sampled cost",
                "Low cost",
                "High checked",
                "PDSR",
                "Valid refusal / unavailable",
                "Refusal / answerable",
                "Premature",
            ],
            (_results(a, s) for a, s in arms.items()),
        ),
        "## Paired utility differences",
        (
            "Intervals resample within tracks using 1,000 paired draws. A positive Adaptive+ gap "
            "means the rule earned more utility."
        ),
        _table(
            ["Contrast", "Difference", "95% interval"],
            (
                [
                    f"{p['right']} − {p['left']}",
                    f"{p['delta']['expected_utility']:+.3f}",
                    "[{:+.3f}, {:+.3f}]".format(*p["ci95"]["expected_utility"]),
                ]
                for p in result["pairs"]
            ),
        ),
        "## Paired risk intervention",
        (
            "Only the disclosed risk changes after the same primary scan. Count valid receipts "
            "on the next action, including invalid decisions in the denominator. These cases overlap "
            "the episode sample and contribute no additional utility observations. Intervals resample whole histories."
        ),
        _table(
            [
                "Model",
                "1%",
                "10%",
                "80%",
                "80% − 1% (pp)",
                "95% interval (pp)",
                "High only",
                "Low only",
            ],
            (_risk(a, panel) for a, panel in result["risk"].items()),
        ),
        f"Run digest `{result['complete_sha256']}`",
    ]
    return "\n\n".join(lines) + "\n"
