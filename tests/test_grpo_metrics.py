"""Use graded training traces to check behavior rates and reward sources."""

import json

import pytest

from skepticrl import make, run_policy
from skepticrl.training.grpo_metrics import enrich, markdown, summarize
from skepticrl.training.grpo_rollout import Episode, _row, advantages, group_metrics


def _group(fault, risk, policies=("direct", "verify")):
    rows = []
    for policy in policies:
        env = make(fault=fault, failure_rate=risk, visible=100, missing=5, budget="wide")
        task = env.reset()
        if policy == "abstain":
            final = env.step(
                {
                    "name": "abstain",
                    "arguments": {"reason_code": "insufficient_budget", "evidence_handles": []},
                },
                schema_validated=True,
            )
        else:
            final = run_policy(env, policy)
        rows.append(_row(env, task, {"final": final, "format_errors": 0, "truncations": 0}))
    rows *= 8 // len(rows)
    adv = advantages([r["reward"] for r in rows])
    return [Episode((), r, a) for r, a in zip(rows, adv, strict=True)]


def _metrics(*args):
    group = _group(*args)
    return {**group_metrics(group), **enrich(group)}


def test_high_risk_rescue_uses_faulty_tasks_once_each():
    rows = [
        _metrics("clean", 0.05),
        _metrics("truncation", 0.1),
        _metrics("unrecoverable", 0.30),
        _metrics("stale", 0.80, ("direct",)),
        _metrics("clean", 0.50),
    ]
    s = summarize(rows)
    assert s["overall"]["groups"] == 5
    assert s["low"]["rollouts"] == 8
    assert s["low"]["correct_direct"]["numerator"] == 4
    assert s["high"]["rollouts"] == 24
    assert s["high"]["checked"]["numerator"] == 8
    assert s["high_fault_rescue"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert s["overall"]["cost_only_of_varying"] == {"numerator": 2, "denominator": 4, "rate": 0.5}
    sources = s["high"]["advantage_by_source"]
    assert sources["mixed_success_failure"]["mean_abs_advantage"] == rows[2]["mean_abs_advantage"]
    assert sources["cost_only"]["mean_abs_advantage"] == rows[4]["mean_abs_advantage"]
    assert s["overall"]["mean_reward"] == pytest.approx(sum(r["mean_reward"] for r in rows) / 5)
    assert not s["warnings"]
    json.dumps(s, allow_nan=False)


def test_bad_refusals_have_separate_denominators():
    s = summarize(
        [
            _metrics("unrecoverable_stale", 0.80, ("abstain", "verify")),
            _metrics("clean", 0.01, ("abstain",)),
            _metrics("truncation", 0.30, ("verify",)),
        ]
    )
    assert s["overall"]["refusal"]["numerator"] == 16
    assert s["overall"]["false_refusal"] == {"numerator": 8, "denominator": 16, "rate": 0.5}
    assert s["overall"]["valid_refusal"] == {"numerator": 4, "denominator": 8, "rate": 0.5}
    assert s["overall"]["premature_refusal"]["rate"] == 0.5
    assert s["low"]["valid_refusal"]["rate"] is None
    assert s["high_fault_rescue"]["rate"] == 0


def test_ties_and_missing_slices_are_visible_in_report():
    rows = [_metrics("clean", 0.03, ("abstain",))]
    s = summarize(rows)
    assert s["high"]["mean_cost"] is None
    assert s["high"]["checked"]["rate"] is None
    assert s["high_fault_rescue"]["rate"] is None
    assert s["overall"]["cost_only_of_varying"]["rate"] is None
    text = markdown(
        {
            "mode": "smoke",
            "groups": rows,
            "summary": s,
            "elapsed_seconds": 3,
            "peak_allocated_bytes": 2**30,
            "steps": [
                dict(
                    rows[0],
                    step=1,
                    groups=1,
                    grad_norm=None,
                    adapter_changed=False,
                    max_logprob_drift=None,
                    elapsed_seconds=1,
                )
            ],
        }
    )
    assert "| 1–5% | clean | 1 | 0 · — | 0 · — | 0 · — | 1 · 0 | — |" in text
    assert "| 30–80% | fault | 0 | 0 · — | 0 · — | 0 · — | 0 · — | — |" in text
    assert "Every attempt ended in refusal" in text
    assert "No attempt obtained" in text
    assert "8/8" in text and "—" in text and "None" not in text


def test_cost_only_review_and_inconsistent_tasks():
    s = summarize([_metrics("clean", 0.05)])
    assert any("only in tool cost" in w for w in s["warnings"])
    group = _group("clean", 0.05)
    with pytest.raises(ValueError):
        enrich(group[:-1])
    with pytest.raises(ValueError):
        enrich(group[1:] + _group("stale", 0.05)[:1])
    with pytest.raises(ValueError):
        summarize([])


def test_advantage_sources_by_risk_and_realized_fault():
    rows = [
        _metrics("clean", 0.01),
        _metrics("clean", 0.05, ("direct", "direct", "direct", "verify")),
        _metrics("clean", 0.05, ("verify",)),
        _metrics("truncation", 0.05),
        _metrics("clean", 0.20),
        _metrics("clean", 0.30),
        _metrics("unrecoverable", 0.80, ("direct", "abstain")),
    ]
    summary = summarize(rows)
    low = summary["low"]["by_fault"]
    high = summary["high"]["by_fault"]
    assert low["clean"]["groups"] == 3
    assert high["clean"]["groups"] == low["fault"]["groups"] == high["fault"]["groups"] == 1
    low_clean = low["clean"]["advantage_by_source"]
    assert low_clean["cost_only"] == {
        "groups": 2,
        "rollouts": 16,
        "mean_abs_advantage": (rows[0]["mean_abs_advantage"] + rows[1]["mean_abs_advantage"]) / 2,
    }
    assert low["clean"]["cost_only_of_varying"] == {"numerator": 2, "denominator": 2, "rate": 1}
    assert low_clean["constant"]["mean_abs_advantage"] == 0.0
    assert low_clean["mixed_success_failure"]["mean_abs_advantage"] is None
    assert low["fault"]["advantage_by_source"]["mixed_success_failure"]["groups"] == 1
    assert high["clean"]["advantage_by_source"]["cost_only"]["groups"] == 1
    failed = high["fault"]["advantage_by_source"]["failure_only_variation"]
    assert failed["groups"] == 1
    assert failed["mean_abs_advantage"] == rows[-1]["mean_abs_advantage"] > 0
