"""The original decision and the retrospective review must remain distinct."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from skepticrl.training import grpo_audit as audit


def test_compare_guards_does_not_relabel_or_invent_missing_diagnostics():
    before = dict.fromkeys([*audit.monitor.DROPS, *audit.monitor.RISES], 0)
    before.update(low_checks=30, high_checks=62)
    both = dict(before, low_checks=64, high_checks=64)
    observed = {
        "counts": {"before": before, "mid": both, "after": both},
        "decision": "REVIEW",
        "reasons": {"mid": [], "after": []},
    }
    original = deepcopy(observed)
    report = audit.compare_guards(observed)
    assert observed == original
    assert report["recorded_decision"] == "REVIEW" and report["continuous"] is None
    assert report["under_v2"]["decision"] == "HOLD"
    assert report["under_v2"]["would_stop_at_update"] == 4
    assert report["under_v2"]["reasons"]["mid"] == ["low_checks", "check_gap"]


def test_audit_checks_both_archives_before_processing(monkeypatch):
    def reject(root, *, smoke):
        assert (root, smoke) == ("pilot", "smoke")
        raise ValueError("Smoke changed")

    monkeypatch.setattr(audit.pilot, "check", reject)
    with pytest.raises(ValueError, match="Smoke changed"):
        audit.audit("pilot", "smoke")
    monkeypatch.setattr(audit.pilot, "check", lambda *a, **kw: {"mode": "smoke"})
    with pytest.raises(ValueError, match="completed Pilot"):
        audit.audit("smoke", "smoke")


def test_published_aggregate_is_consistent_and_contains_no_rows():
    data = (Path(__file__).resolve().parents[1] / "docs/data/grpo-pilot-audit.json").read_text()
    r = json.loads(data)
    assert r["retrospective"] and r["training"]["rollouts"] == 400
    assert r["guard_comparison"]["continuous"] is None
    assert r["guard_comparison"]["recorded_decision"] == "REVIEW"
    assert r["guard_comparison"]["under_v2"]["decision"] == "HOLD"
    assert r["signal"]["controls"]["all"]["added"] == r["scripted_break_even"]["n"] == 9
    assert r["signal"]["first_four"]["groups"] == 32
    assert r["training"]["updates"] == len(r["signal"]["by_step"]) == 7
    for field in ("case_id", "rl_index", "messages", "token_ids", "policy_sha256", "/Users/"):
        assert field not in data
