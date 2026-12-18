"""Check the public Train results without private model files or GPU access."""

import json
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

import pytest

from skepticrl.training import grpo_monitor as monitor
from skepticrl.training import grpo_paired_audit as audit

DATA = Path(__file__).resolve().parents[1] / "docs/data"


def _branch(weight, direct, checked):
    attempts = [{"checked": False, "direct": True, "reward": r} for r in direct]
    attempts += [{"checked": True, "direct": False, "reward": r} for r in checked]
    return {
        "weight": weight,
        "attempts": attempts,
        "direct_and_checked": bool(direct and checked),
        "direct_submissions": len(direct),
        "receipts": len(checked),
        "mean_reward": fmean(a["reward"] for a in attempts),
    }


def test_weighted_within_world_covariance_keeps_ties_and_missing_windows():
    clean = _branch(0.95, [1, 1], [0.8, 0.8])
    fault = _branch(0.05, [-1, -1], [1, 1])
    fault.update(source="mixed_success_failure", rescue=True)
    tied = _branch(0.95, [], [1] * 4)
    rows = [
        {"step": i, "risk": 0.05, "branches": {"clean": c, "conditional_fault": fault}}
        for i, c in enumerate([clean, tied], 1)
    ]
    result = audit._signals(rows)
    first = 0.95 * (-0.2 / 4) + 0.05 * (2 / 4)
    second = 0.05 * (2 / 4)
    low = result["low"]
    assert low["weighted_covariance"] == pytest.approx((first + second) / 2)
    assert low["weighted_covariance_by_step"] == pytest.approx([first, second, None])
    assert result["high"]["weighted_covariance"] is None


@pytest.mark.parametrize("x,y", [(2, 2), (1, 3), (0, 2), (1, 4)])
def test_two_draw_coverage_against_all_subsets(x, y):
    clean, fault = (_branch(0.5, [1] * n, [0] * (4 - n)) for n in (x, y))
    coverage = audit._coverage([{"branches": {"clean": clean, "conditional_fault": fault}}])
    subsets = product(*(combinations(b["attempts"], 2) for b in (clean, fault)))
    mixed = [all(a["checked"] != b["checked"] for a, b in pair) for pair in subsets]
    assert coverage["both_routes_in_both_worlds"] == int(any(mixed))
    assert coverage["expected_tasks_after_thinning_2_plus_2"] == fmean(mixed)


def test_audit_checks_smoke_stage_and_reload_before_export(monkeypatch):
    run = {"mode": "pilot", "steps": [{}] * 3}

    def check(root, *, smoke):
        assert (root, smoke) == ("paired", "prerequisite")
        return run

    monkeypatch.setattr(audit.pilot, "check", check)
    with pytest.raises(ValueError, match="paired pilot"):
        audit.audit("paired", "prerequisite")
    run.update(mode="paired", continuous={"step_3": {}, "after": {"changed": True}})
    with pytest.raises(ValueError, match="Reload"):
        audit.audit("paired", "prerequisite")


def test_greedy_transitions_require_same_history():
    a = {"case_id": "a", "kind": "low", "outcome": "compute"}
    b = dict(a, case_id="b", outcome="count_orders")
    with pytest.raises(ValueError, match="Unmatched"):
        audit._transitions({"before": {"rows": [a]}, "after": {"rows": [b]}})


def test_frozen_decision_from_public_evidence():
    text = (DATA / "grpo-paired-audit.json").read_text()
    for field in (
        "case_id",
        "rl_index",
        "policy_sha256",
        "token_ids",
        "preflight",
        "scores",
        "rollout_seed",
        '"rows"',
        "/Users/",
        "/workspace/",
        "report.json",
        "adapter_model",
    ):
        assert field not in text
    data = json.loads(text)
    assert data["split"] == "train" and data["decision"] == "HOLD"
    full, first, second, third, reload = data["continuous"]
    assert third | {"phase": "after"} == reload
    assert full["pairs"] == 32
    assert full["delta_log_odds"] > second["delta_log_odds"] > third["delta_log_odds"]
    assert all(data["reasons"][r["phase"]] == [] for r in (first, second, third))
    diagnoses = monitor.reasons(data["greedy"]["before"], data["greedy"]["after"])
    assert diagnoses == ["low_checks", "check_gap"]
    assert data["reasons"]["after"] == [*diagnoses, "gap_order"]
    assert data["greedy_transitions"]["low"]["compute -> count_orders"] == 21
    assert data["history_counts"]["gap"] == {"increases": 4, "decreases": 28, "post_positive": 32}
    stats = data["history_stats"]
    assert stats["bootstrap"] == audit.pairs.protocol()
    for metric in ("log_odds", "p_check"):
        change = stats["change"]["gap"][metric]
        assert change["mean"] == pytest.approx(third["delta_" + metric] - full["delta_" + metric])
        assert change["ci95"][0] < change["mean"] < change["ci95"][1] < 0


def test_public_sampling_totals_and_post_hoc_accounting():
    data = json.loads((DATA / "grpo-paired-audit.json").read_bytes())
    plan = json.loads((DATA / "grpo-paired-plan.json").read_bytes())
    train = data["training"]
    windows = train["pre_update_windows"]
    assert sum(w["rollouts"] for w in windows) == train["rollouts"] == plan["max_attempts"]
    assert sum(w["active_branches"] for w in windows) == 73
    assert train["updates"] == len(windows) == sum(w["adapter_changed"] for w in windows) == 3
    clean, fault = (train["branches"][name] for name in plan["branches"])
    for b in (clean, fault):
        assert b["direct"]["attempts"] + b["with_receipt"]["attempts"] == 192
        assert sum(b["sources"].values()) == train["tasks"] == 48
    assert sum(w["fault_rescues"] for w in windows) == fault["rescues"] == 34
    assert fault["direct"]["successes"] == 0 and fault["with_receipt"]["successes"] == 118
    signals = data["post_hoc"]
    assert signals["all"]["both_routes_in_both_worlds"] == 27
    assert signals["all"]["expected_tasks_after_thinning_2_plus_2"] == 8.5
    for name in ("low", "mid", "high", "all"):
        band = signals[name]
        counts = band["tasks_by_step"]
        if name != "all":
            assert counts == [r[name] for r in plan["risk_counts"]]
        assert fmean(band["weighted_covariance_by_step"], weights=counts) == pytest.approx(
            band["weighted_covariance"]
        )
    assert max(signals["low"]["weighted_covariance_by_step"]) < 0
    assert min(signals["all"]["weighted_covariance_by_step"]) > 0
