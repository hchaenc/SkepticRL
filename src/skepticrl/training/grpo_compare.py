"""Paired, forward-only comparison of the original Full and first Pilot endpoints."""

import json
import math
from statistics import fmean, median

from ..benchmark.store import digest, encode
from ..evaluation.comparison_report import _table
from . import grpo_continuous as continuous
from . import grpo_pair_stats as paired
from . import grpo_pilot as pilot
from . import grpo_preflight as gate
from .grpo_adapter import attach_starting_adapter
from .grpo_pilot import require

# The canonical report digest is also published in docs/data/grpo-pilot-audit.json.
PILOT_SHA = "a51f9b2b4bc0c68ab0b4387e8e3e430ab37f04f53a184ef202c055aa9f02b613"
CONFIG_SHA = "cc22c5ac6fca777376d0495aa5e8b9417be38c88d9c5ed9ebd36398c28116369"
PHASES = {"full": "before", "pilot": "after"}


def source(root, smoke):
    """Authenticate the first Pilot, including its dependency and PEFT scaling config."""
    report = pilot.check(root, smoke=smoke)
    require(digest(encode(report)) == PILOT_SHA, "Expected the original seven-update Pilot")
    require(
        digest((root / "adapter/adapter_config.json").read_bytes()) == CONFIG_SHA,
        "Wrong Pilot adapter configuration",
    )
    return report


def _greedy(source, arm):
    return source["panels"][PHASES[arm]]["rows"][: 2 * continuous.PAIRS]


def plan(source):
    return {
        "schema": "orders-grpo-endpoints-v1",
        "base": pilot.BASE,
        "revision": pilot.PIN,
        "pilot_sha256": PILOT_SHA,
        "pilot_config_sha256": CONFIG_SHA,
        "smoke_sha256": source["smoke_sha256"],
        "policy_sha256": {"full": pilot.FULL_TENSORS, "pilot": source["reloaded_sha256"]},
        "continuous": continuous.protocol(),
        "bootstrap": paired.protocol(),
        "archived_greedy": {
            arm: {
                kind: sum(r["checked"] for r in _greedy(source, arm) if r["kind"] == kind)
                for kind in ("low", "high")
            }
            for arm in PHASES
        },
    }


def _switches(source, arms):
    """Describe the archived low-risk compute-to-check cases without reselecting on scores."""
    indices = []
    for i, (before, after) in enumerate(
        zip(_greedy(source, "full"), _greedy(source, "pilot"), strict=True)
    ):
        if before["kind"] == "low" and before["outcome"] == "compute" and after["checked"]:
            indices.append(i)
    result = {"n": len(indices)}
    for arm in PHASES:
        low = [continuous._stats(arms[arm]["rows"][i]["scores"]) for i in indices]
        result[arm] = {
            "mean_p_check": fmean(x["p_check"] for x in low) if low else None,
            "median_abs_log_odds": median(abs(x["log_odds"]) for x in low) if low else None,
        }
    return result


def _summary(source, arms):
    require(set(arms) == PHASES.keys(), "Expected exactly two policies")
    for arm, sha in plan(source)["policy_sha256"].items():
        require(arms[arm]["policy_sha256"] == sha, f"Unexpected {arm} policy digest")
    stats = paired.summarize(arms["full"]["rows"], arms["pilot"]["rows"])
    stats["archived_low_switches"] = _switches(source, arms)
    return stats


def _active_digest(model):
    from peft import get_peft_model_state_dict

    require(model.active_adapters == ["default"], "Expected only the default adapter")
    return pilot.tensor_digest(
        get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
    )


def _measure(model, tokenizer, arm, expected):
    model.eval()
    require(_active_digest(model) == expected, f"Wrong active adapter for {arm}")
    print(f"Scoring {arm} · {continuous.PAIRS} Train pairs · no generation", flush=True)
    rows = continuous.collect(model, tokenizer)
    require(_active_digest(model) == expected, "Adapter changed during measurement")
    return {"policy_sha256": expected, "rows": rows}


def _manifest(root):
    files = {}
    for name in ("report.json", "report.md"):
        path = root / name
        require(path.is_file() and not path.is_symlink(), f"Missing or invalid {name}")
        files[name] = digest(path.read_bytes())
    return {"schema": "grpo-endpoints-result-v1", "files": files}


def run(source, bundle, pilot_dir, root):
    """Use a single unmerged BF16 base, sequential FP32 adapters and identical HF inputs."""
    require(not root.exists(), "Choose a fresh diagnostic directory")
    root.mkdir(parents=True)
    contract = plan(source)
    print("Checking Full 238 · 16 fixed probes · no training", flush=True)
    model, tokenizer, preflight = gate.load_verified_full(bundle)
    policies = contract["policy_sha256"]
    arms = {"full": _measure(model, tokenizer, "full", policies["full"])}
    # Unload, never merge. Reuse exactly the same loader as the Pilot reload check.
    model = attach_starting_adapter(model.unload(), pilot_dir / "adapter")
    arms["pilot"] = _measure(model, tokenizer, "pilot", policies["pilot"])
    report = {
        "plan": contract,
        "preflight": preflight,
        "arms": arms,
        "summary": _summary(source, arms),
    }
    (root / "report.json").write_bytes(encode(report) + b"\n")
    (root / "report.md").write_text(render(report))
    seal = root / "complete.tmp"
    seal.write_bytes(encode(_manifest(root)) + b"\n")
    seal.rename(root / "complete.json")


def _matches(actual, expected):
    # Derived libm values can differ by a few ulps between the Pod and the Mac.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        return math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def check(source, root):
    seal = root / "complete.json"
    require(
        not root.is_symlink() and seal.is_file() and not seal.is_symlink(), "Unsealed comparison"
    )
    require(json.loads(seal.read_bytes()) == _manifest(root), "Comparison hash mismatch")
    report = json.loads((root / "report.json").read_bytes())
    require(encode(report["plan"]) == encode(plan(source)), "Comparison plan mismatch")
    gate.validate_preflight(report["preflight"])
    require(
        _matches(report["summary"], _summary(source, report["arms"])), "Comparison summary mismatch"
    )
    require((root / "report.md").read_text() == render(report), "Comparison text mismatch")
    return report


def render(report):
    summary = report["summary"]
    previous = report["plan"]["archived_greedy"]
    n = summary["bootstrap"]["pairs"]
    switches = summary["archived_low_switches"]

    def interval(values, scale=1):
        a, b = values
        return f"[{scale * a:+.3f}, {scale * b:+.3f}]"

    def effect(level, metric, scale):
        change = summary["change"][level][metric]
        return f"{scale * change['mean']:+.3f} {interval(change['ci95'], scale)}"

    runtime = report["preflight"]["candidate_runtime"]
    lines = [
        "# Full 238 and Pilot 7 · Train diagnostic",
        f"HF on {runtime['gpu']} · Full preflight passed · same base and tokenizer.",
        (
            f"Same {n} histories at both risks. The gap is 80% minus 1%. "
            "Check probabilities are conditional on four tool names given a forced call prefix "
            "at temperature 1. Mass is the total probability of those names."
        ),
        _table(
            [
                "Policy",
                "1% check",
                "80% check",
                "Gap in pp [95% CI]",
                "Log odds gap [95% CI]",
                "1% mass",
                "80% mass",
            ],
            (
                [
                    arm,
                    f"{s['low']['p_check']:.3%}",
                    f"{s['high']['p_check']:.3%}",
                    f"{100 * s['delta_p_check']:+.3f} {interval(ci['p_check'], 100)}",
                    f"{s['delta_log_odds']:+.3f} {interval(ci['log_odds'])}",
                    f"{s['low']['mass']:.3%}",
                    f"{s['high']['mass']:.3%}",
                ]
                for arm in PHASES
                for s, ci in [(summary[arm], summary["gap_ci95"][arm])]
            ),
        ),
        "## Pilot minus Full",
        _table(
            ["Contrast", "Check change in pp [95% CI]", "Log odds change [95% CI]"],
            (
                [label, effect(k, "p_check", 100), effect(k, "log_odds", 1)]
                for k, label in (("low", "1%"), ("high", "80%"), ("gap", "Gap"))
            ),
        ),
        (
            "A positive low-risk change indicates higher conditional checking. "
            "A positive Pilot gap indicates residual sensitivity on average. "
            "Compare the log odds gap as probabilities approach saturation."
        ),
        "## Archived greedy choices on the same subset",
        _table(
            ["Policy", "1% checked", "80% checked"],
            (
                [arm, f"{previous[arm]['low']}/{n}", f"{previous[arm]['high']}/{n}"]
                for arm in PHASES
            ),
        ),
    ]
    if switches["n"]:
        lines.extend(
            [
                (
                    f"On the {switches['n']} low-risk histories that went from compute to checking, "
                    "smaller absolute log odds indicate closer competition between compute and all three "
                    "check names combined. This subset was selected by its greedy outcomes."
                ),
                _table(
                    ["Policy", "Mean conditional check", "Median absolute log odds"],
                    (
                        [
                            arm,
                            f"{switches[arm]['mean_p_check']:.3%}",
                            f"{switches[arm]['median_abs_log_odds']:.3f}",
                        ]
                        for arm in PHASES
                    ),
                ),
            ]
        )
    b = summary["bootstrap"]
    lines.append(
        f"{b['resamples']:,} paired bootstrap resamples of histories, seed {b['seed']}. "
        "Intervals describe variation across these histories conditional on the two checkpoints. "
        "The scores cannot identify the first affected update or certify deployment performance."
    )
    return "\n\n".join(lines) + "\n"
