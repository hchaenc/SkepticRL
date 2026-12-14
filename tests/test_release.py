"""Guard the published decision against changes in prompts, tools and task selection."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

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


def test_published_dev_cohorts_and_matched_pagination():
    from skepticrl.agents.batch import remaining_cases
    from skepticrl.agents.study import REFERENCE_REVISION
    from skepticrl.benchmark.store import digest, encode

    data = ROOT / "docs/data"
    pilot = json.loads((data / "matched-pilot.json").read_bytes())
    other = json.loads((data / "matched-remaining.json").read_bytes())
    ref = json.loads((data / "strong-reference.json").read_bytes())
    records = [vars(c) for c in cases("dev")]
    for report, selected in [(ref, pilot_cases(records)), (other, remaining_cases(records))]:
        assert report["sources"]["dev_sha256"] == PINS["dev"]
        ids = [c["task_id"] for c in selected]
        assert report["sources"]["selection_sha256"] == digest(encode(ids))
        assert (
            report["sources"]["scripted_episodes_sha256"]
            == pilot["sources"]["scripted_episodes_sha256"]
        )
        assert (report["resamples"], report["bootstrap_seed"]) == (1000, 42)
    assert ref["pilot"]["arms"]["4B"] == pilot["arms"]["AB"]
    assert other["revision"] == REVISION
    assert all((s["n"], s["n_deployment"]) == (800, 450) for s in other["arms"].values())
    counts = other["arms"]["AB"]["counts"]
    assert counts["success_rate"] == {"numerator": 549, "denominator": 800}
    assert counts["sampled_fault_success"] == {"numerator": 0, "denominator": 101}
    for model, revision in [("4B", REVISION), ("32B", REFERENCE_REVISION)]:
        page = ref["pagination"][model]
        assert page["revision"] == ref["sources"]["models"][model]["revision"] == revision
        assert set(page["cells"]) == {"matched", "per_page"}
        for cells in page["cells"].values():
            assert set(cells) == {"50", "100", "150"}
            assert all(c["n"] == 30 and c["n_groups"] == 10 for c in cells.values())
        matched = page["cells"]["matched"]
        reads = [matched[n]["behavior"]["replica_read_rate"] for n in ("100", "50")]
        assert reads == ([1.0, 0.0] if model == "4B" else [0.0, 13 / 30])
        delta = page["vs_100"]["matched"]["50"]["delta"]["replica_read_rate"]
        assert delta == pytest.approx(reads[1] - reads[0])


def test_selection_counts_and_proof_coverage_match_the_published_plan():
    data = ROOT / "docs/data"
    coverage = json.loads((data / "teacher-coverage.json").read_bytes())
    audit = json.loads((data / "teacher-selection.json").read_bytes())
    assert audit["plan_sha256"] == coverage["plan_sha256"]
    assert sum(coverage["total"].values()) == 2000
    full = audit["2000"]
    for name, costs in full["costs"].items():
        assert costs["retained"] == coverage["accepted_by_script"][name]["accepted"]
    assert sum(v["success"] - v["retained"] for v in full["costs"].values()) == 449
    assert full["bands"]["1-5%"]["ap"] == [196, 798]
    assert full["bands"]["1-5%"]["fallback"] == [519, 798]
    assert full["bands"]["all"]["ap_metadata"] == 0
    sample = audit["120"]["refusals"]
    assert sample["dual_stale_cases"] == 20
    assert (sample["fallback_missing_records"], sample["fallback_stale_sources"]) == (40, 0)


def test_published_reports_exclude_private_records_and_endpoints():
    for path in (ROOT / "docs/data").glob("*.json"):
        text = path.read_text(encoding="utf-8")
        for key in (
            "task_id",
            "task_ids",
            "group_id",
            "trace",
            "actions",
            "messages",
            "evidence_handles",
            "endpoint_sha256",
            "base_url",
            "api_key",
            "rows_preview",
        ):
            assert f'"{key}"' not in text, (path, key)
        for fragment in ("/Users/", "127.0.0.1", "ssh.runpod", "https://", "http://"):
            assert fragment not in text, (path, fragment)
