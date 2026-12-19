"""Apply the Week 4D.0 rule only to a verified, complete Dev comparison."""

from ..training import decision_plan
from . import decision_behavior, decision_response
from .comparison_report import _table
from .grpo_targets import FULL, _numerator


def _check_full(risk, parent):
    if (
        risk["log_odds_gap"] != decision_plan.FULL_GAP
        or parent["expected_utility"] != FULL["utility"]
        or _numerator(parent, "pdsr", 20) != FULL["pdsr"]
        or _numerator(parent, "abstention_recall", 28) != FULL["valid_refusal"]
        or _numerator(parent["skills"], "false_refusal_rate", 172) != FULL["false_refusal"]
        or _numerator(parent, "recovery_rate", 14) != decision_plan.RECOVERY
        or _numerator(parent["format"], "episode_format_error_rate", 200)
        != decision_plan.FORMAT_ERRORS
    ):
        raise ValueError("Full 238 replay differs from the frozen Dev reference")


def summarize(cohorts, rows, revisited, episodes):
    response = decision_response.analyze(rows, revisited)
    behavior = decision_behavior.summarize(episodes)
    _check_full(response["risk"]["full"], behavior["arms"]["full"])
    arms = {
        arm: {
            "update": decision_plan.UPDATES,
            "risk": response["risk"][arm],
            "episodes": behavior["arms"][arm],
            "log_odds_gap": response["risk"][arm]["log_odds_gap"],
        }
        for arm in decision_plan.ARMS
    }
    return {
        "response": response,
        "behavior": behavior,
        "admission": decision_plan.review(cohorts, arms),
    }


_RULES = {
    "goals": {
        "low": "1% checks ≤ 104/349",
        "high": "80% checks ≥ 332/349",
        "gap": "Greedy endpoint difference ≥ 65 pp",
    },
    "guards": {
        "valid_endpoints": "All 349 decisions valid at each endpoint",
        "utility": f"Utility ≥ {FULL['utility']}",
        "pdsr": "PDSR ≥ 17/20",
        "valid_refusal": "Valid refusals ≥ 25/28",
        "false_refusal": "False refusals 0/172",
    },
    "extra_guards": {
        "observable_recovery": "Observable recovery 14/14",
        "episode_format_errors": "Episodes with format errors 0/200",
    },
}


def _diagnostics(report):
    gate = report["full_probe"]
    rows = []
    for arm, name in zip(decision_plan.ARMS, ("Continued Full", "Weighted"), strict=True):
        losses = report["validation"][arm]
        rows.append(
            [name, *(f"{losses['val_loss_' + k]:.8f}" for k in ("all", "required", "optional"))]
        )
    return "\n\n".join(
        [
            "## Verification and training diagnostics",
            (
                f"Full 238 passed the original HF probe on {report['runtime']['gpu']}. "
                f"RMSE {gate['rmse']['full']:.6f} and maximum absolute error "
                f"{gate['max_absolute']:.6f} cover all {gate['positions']} positions "
                f"across {gate['probe_count']} prompts. Both step-48 adapters have separate file "
                "and live tensor checks."
            ),
            (
                "Unweighted step-48 token loss covers the 100 validation dialogues. "
                "The first-decision table separately measures the 67 eligible decisions. "
                "Neither validation readout enters the Dev rule."
            ),
            _table(["Model", "All targets", "Required", "Optional"], rows),
        ]
    )


def markdown(report):
    review = report["admission"]
    include = "decision_weighted" in review["test_arms"]
    flags = [
        [title, *("Pass" if review["arms"][a][group][k] else "Fail" for a in decision_plan.ARMS)]
        for group, tests in _RULES.items()
        for k, title in tests.items()
    ]
    flags.append(
        [
            "G strictly above both Full 238 and Continued Full",
            "Control",
            "Pass" if review["mechanism_pass"] else "Fail",
        ]
    )
    return (
        "\n\n".join(
            [
                "# Decision-weighted SFT · step 48 · Dev",
                "**Add Decision-weighted to the Test panel.**"
                if include
                else "**Keep the original five Test policies.**",
                (
                    "Full 238 remains the primary policy. Both continuations started from Full 238. "
                    "Admission requires every weighted check below, using unrounded values. "
                    "The control cannot enter Test. No Test examples are evaluated here."
                ),
                _table(["Frozen requirement", "Continued Full", "Weighted"], flags),
                decision_response.render(report["response"]).strip(),
                decision_behavior.render(report["behavior"]),
                _diagnostics(report),
                f"Verified collection `{report['collection_sha256']}`.",
            ]
        )
        + "\n"
    )
