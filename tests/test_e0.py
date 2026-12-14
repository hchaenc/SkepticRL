"""Analytic checks for the small E0 model, independent of the full tool environment."""

import csv

import pytest

from skepticrl.e0 import evaluate, run


def test_reference_rewards_and_threshold():
    # Clean, repaired and unrecoverable branches cost 3, 13 and 8, respectively.
    policies = evaluate(0.05, recoverability=0.5)
    assert policies["answer"].utility == pytest.approx(0.8873333333)
    assert policies["verify"].utility == pytest.approx(0.9475)
    assert policies["verify"].cost == pytest.approx(0.95 * 3 + 0.025 * (13 + 8))
    assert policies["verify"].success == pytest.approx(1)
    assert policies["abstain"].utility == pytest.approx(-0.3 * 0.975)
    assert policies["abstain"].success == 0
    assert evaluate(0.015, recoverability=0.5)["optimal"].action == "answer"
    assert evaluate(0.016, recoverability=0.5)["optimal"].action == "count"


def test_replica_first_uses_observed_cursor():
    # Counting first leaves only 7 for two pages. Reading the replica first
    # lets us pay for a count only if the replica also ends at 100.
    policies = evaluate(0.2, check_cost=7, budget=15)
    assert policies["verify"].success == pytest.approx(0.86)
    assert policies["optimal"].action == "replica"
    assert policies["optimal"].success == pytest.approx(1)
    assert policies["optimal"].cost == pytest.approx(0.14 * 11 + 0.86 * 13)


def test_no_free_access_to_hidden_state():
    # With no budget left, the best decision is a single choice for all worlds.
    v = evaluate(0.5, budget=1)
    assert v["optimal"].action == "answer"
    assert v["optimal"].success == 0.5
    assert v["optimal"].utility == pytest.approx(-0.1)
    assert v["verify"].utility == -0.5
    assert v["random"].utility == pytest.approx((v["answer"].utility + v["abstain"].utility) / 2)
    assert evaluate(1, budget=1, recoverability=0)["optimal"].success == 0


def test_unrecoverable_requires_count_and_replica():
    assert evaluate(1, budget=7, recoverability=0)["optimal"].success == 0
    v = evaluate(1, budget=8, recoverability=0)["optimal"]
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


def test_output_contract(tmp_path):
    pytest.importorskip("matplotlib")
    run(tmp_path)
    with (tmp_path / "policies.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 10 * 10 * 6
    assert all(float(r["regret"]) >= -1e-9 for r in rows)
    assert (tmp_path / "decision_boundary.png").read_bytes().startswith(b"\x89PNG")
