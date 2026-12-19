"""Week 4D.5 public results and the five-policy handoff. No models or private records."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import audit_decision_sft

    return audit_decision_sft


@pytest.fixture
def summary(audit):
    return json.loads(audit.PUBLIC.read_bytes())


def test_dev_reapplies_frozen_checks_and_retains_five_policies(audit, summary):
    verdict = audit.verify(summary)
    assert verdict["mechanism_pass"]
    weighted = verdict["arms"]["decision_weighted"]
    assert not weighted["behavior_pass"]
    failures = {
        key
        for group in ("goals", "guards", "extra_guards")
        for key, passed in weighted[group].items()
        if not passed
    }
    assert failures == {"low", "gap", "utility"}
    assert verdict["test_arms"] == ["base", "full", "selective", "paired_step_3", "adaptive_plus"]


def test_public_export_discards_metadata_and_rejects_nested_changes(audit, summary):
    report = {**summary, "full_probe": {"passed": True}, "runtime": {"uuid": "private"}}
    assert audit.extract(report) == summary
    for key in ("task_id", "messages", "token_ids", "uuid", "runtime", "handoff", "full_probe"):
        assert f'"{key}"' not in json.dumps(summary)
    report["response"]["fit"]["full"]["train"]["messages"] = ["private"]
    with pytest.raises(ValueError, match="aggregate"):
        audit.extract(report)


def test_paired_changes_match_both_references(summary):
    response = summary["response"]
    arms = ("full", "continued_full", "decision_weighted")
    for arm, low, high in zip(arms, (195, 261, 240), (345, 349, 349), strict=True):
        risk = response["risk"][arm]
        assert risk["by_risk"][0]["checked"] == low
        assert risk["by_risk"][2]["checked"] == high
        assert risk["greedy_gap"] == pytest.approx((high - low) / 349)
        assert risk["log_odds_gap"] == pytest.approx(risk["log_odds_high"] - risk["log_odds_low"])
        fit = response["fit"][arm]
        assert fit["train_1pct"]["teacher_checked"] == 4
        for metric in ("n", "checked", "extra"):
            assert (
                fit["revisited_1pct"][metric] + fit["not_revisited_1pct"][metric]
                == (fit["train_1pct"][metric])
            )
    for pair in response["contrasts"]:
        a, b = pair["left"], pair["right"]
        for key in ("log_odds_gap", "checked_low", "greedy_gap"):
            diff = response["risk"][b][key] - response["risk"][a][key]
            assert pair["delta"][key] == pytest.approx(diff)
        flips = pair["flips"]["low"]
        assert pair["delta"]["checked_low"] == pytest.approx(
            (flips["direct_to_check"] - flips["check_to_direct"]) / 349
        )
    pairs = {(c["left"], c["right"]): c for c in response["contrasts"]}
    assert pairs["continued_full", "decision_weighted"]["ci95"]["checked_low"][1] < 0
    assert pairs["full", "decision_weighted"]["ci95"]["checked_low"][0] > 0


def test_low_band_and_deployment_totals_have_distinct_denominators(summary):
    models = summary["behavior"]["arms"]
    for name, total, low, checked in (
        ("full", 1114, 303, 28),
        ("continued_full", 1239, 365, 39),
        ("decision_weighted", 1265, 389, 41),
    ):
        model = models[name]
        bands = model["risk_bands"]
        assert sum(b["n"] for b in bands.values()) == model["n_deployment"] == 120
        assert bands["low"]["success"] == bands["low"]["n"] == 48
        assert bands["low"]["checked"] == checked
        assert bands["low"]["mean_cost"] * 48 == pytest.approx(low)
        assert sum(b["mean_cost"] * b["n"] for b in bands.values()) == pytest.approx(total)
        assert model["sampled_mean_cost"] * 120 == pytest.approx(total)
