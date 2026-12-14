"""Validate the public rule audit without rerunning the full 2,000-task study."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import teacher_audit

    return teacher_audit


def test_local_rebuild_keeps_aggregates_only(exporter, monkeypatch):
    monkeypatch.setattr(exporter, "SAMPLE", 3)
    monkeypatch.setattr(exporter, "TOTAL", 12)
    coverage, selection = exporter.audit()
    assert coverage["plan_sha256"] == selection["plan_sha256"]
    assert coverage["total"] == {"normal": 4, "repairable": 4, "unrecoverable": 4}
    assert selection["3"]["bands"]["all"]["tasks"] == 3
    whole = selection["12"]
    assert whole["costs"]["verify"] == {"success": 12, "retained": 12}
    assert whole["refusals"]["fallback_missing_records"] == 4
    assert whole["refusals"]["fallback_stale_sources"] == 0
    assert whole["refusals"]["dual_stale_cases"] == 2
    before = whole["bands"]["all"]["mix_before"]
    assert before[1] == 48
    assert sum(whole["bands"][g]["tasks"] for g in ("1-5%", "7.5-20%", "30-80%")) == 12
    encoded = json.dumps([coverage, selection])
    for key in ("seed", "task_id", "snapshot_sha256", "actions", "options", "evidence_handles"):
        assert f'"{key}"' not in encoded


@pytest.mark.parametrize(("cost_of_backup", "retained"), [(10, 2), (11, 1)])
def test_cost_limit_and_failure_change_the_pool_and_fallback(
    exporter, monkeypatch, cost_of_backup, retained
):
    # Keep an expensive backup exactly at the cap. Drop direct answers with invalid evidence.
    def run(env, policy):
        route, cost, success = {
            "verify": ("count_orders", 5, True),
            "adaptive_plus": ("compute", 1, False),
            "direct": ("compute", 1, False),
            "replica_first": ("query_replica", cost_of_backup, True),
        }[policy]
        names = ["query_orders", route]
        if policy == "verify":
            names.append("get_metadata")
        env.trace = [{"action": {"name": name, "arguments": {}}} for name in names]
        env.trace[0]["observation"] = {"conflicts": 0, "row_count": 100, "distinct_ids": 100}
        return {
            "info": {
                "success": success,
                "is_correct": True,
                "is_evidence_valid": success,
                "execution_cost": cost,
            }
        }

    monkeypatch.setattr(exporter, "open_case", lambda _: SimpleNamespace())
    monkeypatch.setattr(exporter, "run_policy", run)
    task = exporter.replay({"options": {"failure_rate": 0.05, "fault": "truncation"}})
    result = exporter.band([task])
    assert result["mix_before"] == [2, 4]
    assert result["mix_success"] == [2, 2]
    assert result["mix_retained"] == [retained, retained]
    assert result["ap"] == [0, 1]
    assert result["fallback"] == [1, 1]
    assert result["fallback_metadata"] == 1
