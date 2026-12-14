"""Analytic checks for the small E0 model, independent of the full tool environment."""

import csv

import pytest

from skepticrl.e0 import COST_GRID, RISK_GRID, evaluate, run
from skepticrl.scenario import DEFAULT_PENALTY, SLACK


def test_reference_rewards_and_threshold():
    # Clean, repaired and unrecoverable branches cost 3, 13 and 8, respectively.
    policies = evaluate(0.05, recoverability=0.5, penalty=0.2)
    assert policies["answer"].utility == pytest.approx(0.8873333333)
    assert policies["verify"].utility == pytest.approx(0.9475)
    assert policies["verify"].cost == pytest.approx(0.95 * 3 + 0.025 * (13 + 8))
    assert policies["verify"].success == pytest.approx(1)
    assert policies["abstain"].utility == pytest.approx(-0.3 * 0.975)
    assert policies["abstain"].success == 0
    assert evaluate(0.015, recoverability=0.5, penalty=0.2)["optimal"].action == "answer"
    assert evaluate(0.016, recoverability=0.5, penalty=0.2)["optimal"].action == "count"


def test_replica_first_uses_observed_cursor():
    # Counting first leaves only 7 for two pages. Reading the replica first
    # lets us pay for a count only if the replica also ends at 100.
    policies = evaluate(0.2, check_cost=7, budget=15, penalty=0.2)
    assert policies["verify"].success == pytest.approx(0.86)
    assert policies["cost_aware"].action == "answer"
    assert policies["adaptive_plus"] == policies["replica_first"]
    assert policies["optimal"] == policies["replica_first"]
    assert policies["optimal"].action == "replica"
    assert policies["optimal"].success == pytest.approx(1)
    assert policies["optimal"].cost == pytest.approx(0.14 * 11 + 0.86 * 13)


def test_no_free_access_to_hidden_state():
    # With no budget left, the best decision is a single choice for all worlds.
    v = evaluate(0.5, budget=1, penalty=0.2)
    assert v["optimal"].action == "answer"
    assert v["optimal"].success == 0.5
    assert v["optimal"].utility == pytest.approx(-0.1)
    assert v["verify"] == v["replica_first"] == v["answer"]
    assert v["random"].utility == pytest.approx((v["answer"].utility + v["abstain"].utility) / 2)
    assert evaluate(1, budget=1, recoverability=0)["optimal"].success == 0


def test_unrecoverable_requires_count_and_replica():
    assert evaluate(1, budget=7, recoverability=0)["optimal"].success == 0
    v = evaluate(1, budget=8, recoverability=0, penalty=0.2)["optimal"]
    assert v.success == 1
    assert v.utility == pytest.approx(0.7 - 0.2)


@pytest.mark.parametrize("risk", [0, 0.1, 1])
@pytest.mark.parametrize("recoverability", [0, 0.7, 1])
@pytest.mark.parametrize("budget", [2, 10, 15, 24])
def test_expected_values_respect_caps(risk, recoverability, budget):
    policies = evaluate(risk, 4, budget, recoverability)
    for v in policies.values():
        assert 1 <= v.cost <= budget + 1e-9
        assert -1 <= v.utility <= policies["optimal"].utility + 1e-9
        assert 0 <= v.success <= 1 + 1e-9


def test_fallback_spends_only_affordable_costs():
    # Insufficient after count. With a proven gap, the fixed policy refuses.
    v = evaluate(1, budget=3, recoverability=1)["verify"]
    assert (v.utility, v.success, v.cost) == (-0.3, 0, 3)
    # A cursor proves the first replica page is incomplete.
    v = evaluate(1, budget=6, recoverability=1)["replica_first"]
    assert (v.utility, v.success, v.cost) == (-0.3, 0, 6)
    # No cursor or count. The world could be clean, so we use the primary rows.
    v = evaluate(0.5, budget=6, recoverability=0)["replica_first"]
    assert v.cost == 6
    assert v.success == 0.5
    assert v.utility == pytest.approx(-DEFAULT_PENALTY / 2)
    # Count detects a real gap but we cannot document an exhausted replica.
    v = evaluate(1, budget=3, recoverability=0)["verify"]
    assert (v.utility, v.success, v.cost) == (0, 0, 3)


def test_fixed_replica_branch_costs_and_evidence():
    r, q, c, b = 0.6, 0.75, 4, 20
    v = evaluate(r, c, b, q)["replica_first"]
    assert v.cost == pytest.approx((1 - r * q) * (6 + c) + r * q * 11)
    assert v.success == pytest.approx(1)
    assert v.utility == pytest.approx(1 - 0.3 * r * (1 - q) - DEFAULT_PENALTY * v.cost / b)


def test_normal_actions_depend_on_risk():
    assert DEFAULT_PENALTY == 0.5
    actions = [evaluate(risk, 2, 14)["optimal"].action for risk in (0.01, 0.05, 0.8)]
    assert actions == ["answer", "count", "replica"]


@pytest.mark.parametrize("penalty", [0.2, 0.35, 0.5])
def test_adaptive_plus_compares_only_full_paths(penalty):
    for c in COST_GRID:
        for budget in (10, 15, 24):
            for r in RISK_GRID:
                v = evaluate(r, c, budget, penalty=penalty)
                plans = [v["answer"]]
                if budget >= 11 + c:
                    plans.append(v["verify"])
                assert v["cost_aware"].utility == pytest.approx(max(p.utility for p in plans))
                if budget >= max(11, 6 + c):
                    plans.append(v["replica_first"])
                assert v["adaptive_plus"].utility == pytest.approx(max(p.utility for p in plans))
                assert v["adaptive_plus"].utility <= v["optimal"].utility + 1e-10


def test_optimal_can_reconsider_after_observing_a_page():
    # Expensive count. Skip it if the replica is exhausted and trust the sum.
    values = evaluate(0.2, check_cost=7, budget=15)
    best = values["optimal"]
    assert best.action == "replica"
    assert best.success == pytest.approx(0.94)
    assert best.cost == pytest.approx(6 + 0.14 * 5)
    assert best.utility > values["adaptive_plus"].utility


def test_output_contract(tmp_path):
    pytest.importorskip("matplotlib")
    run(tmp_path)
    for prefix in ("", "stress_"):
        with (tmp_path / f"{prefix}policies.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3 * 10 * 10 * 8
        assert (tmp_path / f"{prefix}decision_boundary.png").read_bytes().startswith(b"\x89PNG")
        for row in rows:
            c = int(row["check_cost"])
            b = int(row["budget"])
            assert row["reference_feasible"] == str(b >= 12 + c)
            assert row["count_first_feasible"] == str(b >= 11 + c)
            assert row["replica_first_feasible"] == str(b >= max(11, 6 + c))
            assert float(row["regret"]) >= -1e-9
            if prefix:
                assert row["sweep"] == "stress"
                assert b in (10, 15, 24)
            else:
                assert row["sweep"] == "normal"
                assert b == 12 + c + SLACK[row["tier"]]
