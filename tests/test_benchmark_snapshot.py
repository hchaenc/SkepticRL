"""Keep per-episode data out of the release snapshot."""

import json
import sys
from pathlib import Path

import pytest

from skepticrl.agents.study import REVISION


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_snapshot

    return benchmark_snapshot


def _comparison(root, suite, backend):
    assert backend == "vllm"
    tasks = [
        {
            "task_id": "private-task",
            "track": track,
            "risk": risk,
            "fault": fault,
            "arms": {"AB": {"actions": actions, "success": fault == "clean"}},
        }
        for track, risk, fault, actions in [
            ("paired", 0.8, "stale", ["query_replica"]),
            ("observable", 0.5, "clean", ["get_metadata"]),
            ("deployment", 0.2, "clean", ["count_orders"]),
            ("deployment", 0.3, "stale", ["query_replica", "query_replica"]),
            ("deployment", 0.8, "clean", ["get_metadata"]),
        ]
    ]
    source = {
        "settings": {
            "model": "Qwen/Qwen3-4B",
            "revision": REVISION,
            "endpoint": "https://private-host",
        },
        "run_id": "demo",
        "config_sha256": "config",
        "episodes_sha256": "episodes",
    }
    return {
        "backend": backend,
        "resamples": 1000,
        "bootstrap_seed": 42,
        "sources": {"Base" if suite == "smoke" else "AB": source},
        "prompts": {
            "standard": {
                "tasks": tasks,
                "arms": {"AB": {"n": len(tasks)}},
                "pairs": [{"ci95": {"expected_utility": [-0.1, 0.25]}}],
            }
        },
    }


def test_snapshot_only_counts_deployment_and_removes_private_data(exporter, monkeypatch, tmp_path):
    monkeypatch.setattr(exporter, "compare_runs", _comparison)
    result = exporter.snapshot(tmp_path)
    groups = result["deployment"]["AB"]
    assert groups["all"]["n"] == 3
    assert groups["clean"]["successes"] == 2
    assert groups["fault"]["n"] == 1 and groups["fault"]["successes"] == 0
    assert groups["high_risk"] == {
        "n": 2,
        "successes": 1,
        "count_attempts": 0,
        "metadata_attempts": 1,
        "replica_attempts": 1,
    }
    assert result["pilot_pairs"][0]["ci95"]["expected_utility"] == [-0.1, 0.25]
    assert result["sources"]["pilot"]["AB"]["episodes_sha256"] == "episodes"
    encoded = json.dumps(result)
    assert all(token not in encoded for token in ("private", "task_id", "actions", "query_replica"))


def test_snapshot_checks_revision_across_suites(exporter, monkeypatch, tmp_path):
    def different_revision(root, suite, backend):
        result = _comparison(root, suite, backend)
        if suite == "pilot":
            result["sources"]["AB"]["settings"]["revision"] = "different"
        return result

    monkeypatch.setattr(exporter, "compare_runs", different_revision)
    with pytest.raises(ValueError, match="pinned"):
        exporter.snapshot(tmp_path)


def test_missing_runs_cannot_replace_a_published_report(exporter, tmp_path, monkeypatch):
    out = tmp_path / "snapshot.json"
    out.write_text("previous")
    monkeypatch.setattr(sys, "argv", ["snapshot", "--root", str(tmp_path), "--out", str(out)])
    with pytest.raises(SystemExit) as error:
        exporter.main()
    assert error.value.code == 2
    assert out.read_text() == "previous"
