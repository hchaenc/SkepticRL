"""Recheck the public short-run evidence without shipping private model outputs."""

import json
from pathlib import Path

import pytest

from skepticrl.scenario import Settings, sample_fault
from skepticrl.training import grpo_schedule as schedule
from skepticrl.training import grpo_short_audit as audit
from skepticrl.training.sampling import plan_cases

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def _row(index):
    settings = Settings(**plan_cases("rl", 1, offset=index)[0].options)
    fault = sample_fault(settings)
    success = 8 if fault == "clean" else 0
    outcome = "correct_answer" if success else "wrong_answer"
    return {
        "rl_index": index,
        "fault": fault,
        "risk": settings.risk,
        "successes": success,
        "valid_refusals": 0,
        "outcomes": {outcome: 8},
    }


def test_first_step_counterfactuals_reproduce_from_the_frozen_schedules():
    public = json.loads((DATA / "grpo-short-audit.json").read_text())
    prices = {}
    for arm in ("a", "b"):
        indices = schedule.schedule(arm)["indices"][:16]
        rows = [_row(i) for i in indices]
        for row in rows:
            i = row["rl_index"]
            if i not in prices:
                prices[i] = audit._contrast(audit._verified_case(row), row)
        expected = public["arms"][arm]["first_update"]["scripted_count_minus_direct"]
        for band, result in audit._routes(rows, prices).items():
            assert result == pytest.approx(expected[band])
    assert len(prices) == public["verified_first_step_prefixes"] == 22


@pytest.mark.parametrize(
    "change",
    [
        {"fault": "clean"},
        {"risk": 0.8},
        {"successes": 1},
        {"valid_refusals": 1},
        {"outcomes": {"wrong_answer": 9, "format_error": -1}},
        {"outcomes": {"bogus": 8}},
        {"outcomes": {"wrong_answer": 7}},
    ],
)
def test_reject_unbound_draw_or_outcome(change):
    with pytest.raises(ValueError):
        audit._verified_case(_row(21) | change)


def test_reject_changed_observable_history(monkeypatch):
    row = _row(21)
    monkeypatch.setattr(audit, "_prefix", lambda options, fault: fault == "stale")
    with pytest.raises(ValueError, match="public decision"):
        audit._contrast(audit._verified_case(row), row)


def test_every_slot_tied_and_missing_band():
    row = dict(
        _row(16), source="constant", mean_abs_advantage=0, mean_reward=1.0, direct_submissions=8
    )
    window = audit._window([row])
    assert window["mixed_abs_advantage_share"] is None
    assert audit._routes([row], {16: (0, 0)})["high"]["expected"] is None


@pytest.fixture
def arms():
    def fixture(arm):
        plan = schedule.schedule(arm)
        traces = {"before": {}, "step_1": {}, "after": {}}
        return {
            "mode": "short",
            "plan": plan,
            "preflight": {},
            "smoke_sha256": "same",
            "continuous": traces,
            "panels": {"before": {}},
            "steps": [{}],
            "groups": [_row(i) for i in plan["indices"][:16]],
        }

    return fixture("a"), fixture("b")


def test_check_sealed_runs_against_same_smoke(monkeypatch, arms):
    seen = []

    def check(root, *, smoke):
        seen.append((root, smoke))
        return arms[root]

    monkeypatch.setattr(audit.pilot, "check", check)
    arms[0]["continuous"]["after"] = {"changed": True}
    with pytest.raises(ValueError, match="Reload"):
        audit.audit(0, 1, smoke="origin")
    assert seen == [(0, "origin"), (1, "origin")]


@pytest.mark.parametrize("field", ["smoke_sha256", "preflight", "continuous", "panels", "groups"])
def test_require_matching_origins_and_shared_slot_observations(arms, field):
    a, b = arms
    b["groups"][0]["rollout_seconds"] = 0.2
    assert audit._baseline(a, b) == 10
    if field == "groups":
        b[field][0]["unexpected"] = 0
    elif field in ("continuous", "panels"):
        b[field]["before"]["changed"] = True
    else:
        b[field] = "changed"
    with pytest.raises(ValueError):
        audit._baseline(a, b)


def test_public_findings_and_privacy():
    text = (DATA / "grpo-short-audit.json").read_text()
    for key in (
        "case_id",
        "rl_index",
        "scores",
        "policy_sha256",
        "token_ids",
        "preflight",
        "/Users/",
        "/workspace/",
        "report.json",
        "rollout_seed",
        '"rows"',
    ):
        assert key not in text
    data = json.loads(text)
    assert data["bootstrap"] == audit.paired.protocol()
    assert data["split"] == "train" and data["matched_first_step_slots"] == 10
    for name, count, faults, direction in (("a", 2, 2, 1), ("b", 1, 0, -1)):
        arm = data["arms"][name]
        assert arm["decision"] == "HOLD" and arm["updates"] == count
        assert len(arm["pre_update_windows"]) == count
        window = arm["pre_update_windows"][0]
        assert window["faults"] == faults and window["attempts"] == 128
        assert sum(window["sources"].values()) == 16
        delta = arm["first_update"]["log_odds_change_vs_full"]
        left, right = delta["gap"]["ci95"]
        assert left < 0 < right
        assert all(x * direction > 0 for x in delta["midpoint"]["ci95"])
        assert delta["midpoint"]["mean"] == pytest.approx(
            (delta["high"]["mean"] + delta["low"]["mean"]) / 2
        )
    b = data["arms"]["b"]
    assert b["fault_outcomes_after_reload"]["without_receipt"] == {
        "invalid_evidence": 1,
        "wrong_answer": 8,
    }
    assert b["greedy_after_reload"]["high_checks"] == 35
    assert data["first_step_log_odds_b_minus_a"]["gap"]["mean"] == pytest.approx(0.08329477)
