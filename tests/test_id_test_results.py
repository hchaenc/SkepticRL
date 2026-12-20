"""Public ID Test arithmetic and synthetic extraction checks. No benchmark or model files."""

import gzip
import json
from pathlib import Path

import pytest

from skepticrl.benchmark import store
from skepticrl.evaluation import final_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import audit_id_test

    return audit_id_test


def test_public_reproduction_does_not_open_private_inputs(audit, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Public verification opened a benchmark split or private archive")

    monkeypatch.setattr(store, "load_split", forbidden)
    monkeypatch.setattr(audit, "extract", forbidden)
    summary = audit.load_public()
    report = summary["report"]
    assert final_report.markdown(report) == (ROOT / "docs/id-test-tables.md").read_text()
    assert (len(report["pairs"]), len(report["risk_pairs"]), len(report["skill_pairs"])) == (
        10,
        10,
        6,
    )
    assert report["cohort"]["risk_decisions"] == 797 * 3
    for key in ("runtime", "uuid", "run_id", "turns", "token_ids", "row", "binding"):
        assert f'"{key}"' not in json.dumps(summary)


@pytest.mark.parametrize("change", ["field", "arm", "risk", "cost", "sign"])
def test_export_rejects_unreviewed_data(audit, change):
    summary = audit.load_public()
    report = summary["report"]
    if change == "field":
        report["arms"]["full"]["skills"]["token_ids"] = []
    elif change == "arm":
        report["arms"].pop("selective")
    elif change == "risk":
        report["risk"]["full"]["by_risk"][0]["checked"] += 1
    elif change == "cost":
        summary["posthoc"]["deployment_by_outcome"]["clean"]["cost_delta"] += 1
    else:
        pair = audit._contrast(report)
        pair["left"], pair["right"] = pair["right"], pair["left"]
    with pytest.raises(ValueError, match="reviewed"):
        audit.verify(summary)


def test_paired_utility_and_risk_use_their_own_denominators(audit):
    summary = audit.load_public()
    report, detail = summary["report"], summary["posthoc"]
    pair = audit._contrast(report)
    assert (pair["wins"], pair["losses"], pair["both_success"], pair["both_failure"]) == (
        126,
        0,
        2057,
        17,
    )
    assert detail["triplets_gained"] == 58 and detail["triplets_lost"] == 0
    assert detail["by_track"]["paired"]["wins"] == 2 * 58
    assert detail["by_track"]["deployment"]["wins"] == 10
    assert detail["wins_with_new_evidence"] == pair["wins"]
    lo, hi = pair["ci95"]["expected_utility"]
    assert lo < 0 < hi
    assert pair["ci95"]["pdsr"][0] > 0
    assert pair["ci95"]["success_rate"][0] > 0
    for model, low, high in (("full", 414, 782), ("paired_step_3", 701, 796)):
        assert report["risk"][model]["high_minus_low"] == pytest.approx((high - low) / 797)
    full, paired = (report["arms"][arm] for arm in ("full", "paired_step_3"))
    for name, band in detail["deployment_by_risk"].items():
        a, b = full["risk_bands"][name], paired["risk_bands"][name]
        assert band["n"] == a["n"] == b["n"]
        assert band["success_delta"] == b["success"] - a["success"]
        assert band["cost_delta"] == pytest.approx((b["mean_cost"] - a["mean_cost"]) * a["n"])
    clean = detail["deployment_by_outcome"]["clean"]
    assert clean["cost_delta"] == pytest.approx(
        (paired["sampled_clean_mean_cost"] - full["sampled_clean_mean_cost"]) * 797
    )
    assert clean["cost_delta"] == 1022
    assert clean["utility_contribution"] == pytest.approx(-0.01742062)
    assert sum(row["cost_delta"] for row in detail["deployment_by_risk"].values()) == 1200
    detail["deployment_by_outcome"]["fault_wins"]["utility_contribution"] *= 100
    with pytest.raises(ValueError, match="deployment_by_outcome"):
        audit._reconcile(report, detail)


def test_accounting_joins_by_task_and_keeps_losses_and_failed_rewards(audit):
    def row(i, track, fault, success, reward, cost):
        return {
            "task_id": str(i),
            "track": track,
            "split": "test",
            "policy": "standard",
            "fault": fault,
            "group_id": "g" if track == "paired" else None,
            "success": success,
            "reward": reward,
            "cost": cost,
            "risk": 0.1,
            "behavior": dict.fromkeys(audit._RECEIPTS, False),
        }

    full = [
        row(0, "paired", "clean", True, 0.8, 2),
        row(1, "paired", "truncation", True, 0.7, 6),
        row(2, "paired", "unrecoverable", True, 0.5, 6),
        row(3, "observable", "conflict", True, 0.5, 6),
        row(4, "deployment", "clean", True, 0.8, 2),
        row(5, "deployment", "truncation", False, -1, 2),
        row(6, "deployment", "stale", True, 0.7, 4),
    ]
    grpo = [dict(x) for x in full]
    grpo[2].update(success=False, reward=-1)
    grpo[4].update(reward=0.6, cost=4)
    grpo[5].update(success=True, reward=0.5, cost=5)
    grpo[6].update(success=False, reward=-1, cost=2)
    stats = audit.decompose(full, grpo[::-1])
    assert (stats["triplets_gained"], stats["triplets_lost"]) == (0, 1)
    assert stats["wins_with_new_evidence"] == 0
    assert stats["deployment_by_outcome"]["fault_wins"]["utility_contribution"] == 1.5 / 3
    assert stats["deployment_by_outcome"]["fault_losses"]["utility_contribution"] == -1.7 / 3
    assert stats["deployment_by_risk"]["middle"]["utility_contribution"] == pytest.approx(-0.4 / 3)
    grpo[1]["budget"] = 99
    with pytest.raises(ValueError, match="Mismatched"):
        audit.decompose(full, grpo)


def test_extraction_checks_decision_slots_but_only_counts_episodes(audit, tmp_path):
    hashes = []
    for index, level in enumerate([None, 0.01]):
        body = {"binding": ["runtime", "full", "id", level], "data": {"row": {"cost": index}}}
        hashes.append(store.digest(store.encode(body)))
        path = tmp_path / f"{index:04d}.json.gz"
        path.write_bytes(gzip.compress(store.encode({**body, "sha256": hashes[-1]})))
    seal = store.digest(store.encode(hashes))
    assert audit._sealed_rows(tmp_path, seal) == [{"cost": 0}]
    body["data"]["row"]["cost"] += 1
    path.write_bytes(gzip.compress(store.encode({**body, "sha256": hashes[-1]})))
    with pytest.raises(ValueError, match="Modified"):
        audit._sealed_rows(tmp_path, seal)
    path.unlink()
    with pytest.raises(ValueError, match="shard seal"):
        audit._sealed_rows(tmp_path, seal)


def test_figure_uses_paired_interval_and_deployment_cost(audit):
    pytest.importorskip("matplotlib")
    import plot_id_test

    report = audit.load_public()["report"]
    report["arms"]["full"]["sampled_mean_cost"] = 8.0
    report["arms"]["full"]["mean_cost"] = 15.0
    fig = plot_id_test.plot(report)
    labels = [s.get_text() for s in fig.texts]
    assert "8.00" in labels and "15.00" not in labels
    assert "−0.0028   [−0.0119, +0.0080]" in labels
    assert "797 paired histories" in labels
