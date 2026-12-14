"""Guard the published decision against changes in prompts, tools and task selection."""

import json
from dataclasses import replace
from pathlib import Path

from skepticrl.agents.batch import _settings, pilot_cases
from skepticrl.agents.study import REVISION, study_runs
from skepticrl.benchmark.generator import cases
from skepticrl.benchmark.store import PINS

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_ab_matches_current_protocol_and_reviewed_runs():
    frozen = json.loads((ROOT / "configs/qwen3-4b-ab.json").read_bytes())
    reported = json.loads((ROOT / "docs/data/qwen3-dev.json").read_bytes())
    assert frozen["arm"] == "AB" and frozen["prompt"] == "standard"
    assert frozen["sources"] == reported["sources"]["pilot"]
    cfg = replace(study_runs("pilot", "vllm")["AB"], revision=REVISION)
    assert cfg.prompt == frozen["prompt"] and reported["revision"] == REVISION
    assert (cfg.guidance, cfg.tool_version, cfg.enable_thinking) == (
        "pagination",
        "clarified",
        False,
    )
    manifest = frozen["settings"]["dataset"]
    assert manifest["split"] == "dev" and manifest["sha256"] == PINS["dev"]
    selected = pilot_cases([vars(c) for c in cases("dev")])
    expected = _settings(cfg, manifest, selected)
    del expected["endpoint_sha256"]
    assert expected == frozen["settings"]


def test_public_data_keeps_sampled_risk_separate_and_contains_no_episode_records():
    text = (ROOT / "docs/data/qwen3-dev.json").read_text()
    for field in ("task_id", "endpoint_sha256", "actions", "base_url", "messages", "api_key"):
        assert f'"{field}"' not in text
    results = json.loads(text)
    assert set(results["pilot"]) == {"A", "B", "AB"}
    assert set(results["smoke"]) == {"standard", "verify", "double_pass"}
    assert sum(s["n"] for group in results["smoke"].values() for s in group.values()) == 396
    for arm, stats in results["pilot"].items():
        assert stats["n"] == 100 and stats["n_deployment"] == 50
        d = results["deployment"][arm]
        assert d["all"]["n"] == 50
        for k in ("n", "successes"):
            assert d["clean"][k] + d["fault"][k] == d["all"][k]
    ab = results["deployment"]["AB"]
    assert (ab["clean"]["successes"], ab["fault"]["successes"]) == (41, 0)


def test_published_pilot_uses_the_frozen_run_and_only_public_aggregates():
    repo = Path(__file__).resolve().parents[1]
    frozen = json.loads((repo / "configs/qwen3-4b-ab.json").read_bytes())
    raw = (repo / "docs/data/matched-pilot.json").read_bytes()
    stats = json.loads(raw)
    assert stats["sources"]["AB"] == frozen["sources"]["AB"]
    assert stats["sources"]["selection_sha256"] == frozen["settings"]["selection_sha256"]
    assert len(stats["arms"]) == 6 and len(stats["pairs"]) == 5
    assert all(s["n"] == 100 and s["n_deployment"] == 50 for s in stats["arms"].values())
    assert stats["vs_direct_by_track"]["paired"]["wins"] == 3
    assert stats["vs_direct_by_track"]["deployment"]["losses"] == 1
    assert stats["arms"]["AB"]["counts"]["sampled_fault_success"] == {
        "numerator": 0,
        "denominator": 8,
    }
    for private in (b"task_id", b"endpoint_sha256", b"messages", b"base_url", b"actions"):
        assert private not in raw
