"""Compare replay-checked matrices without starting a model or writing real reports."""

import argparse
import csv
import json
from dataclasses import replace
from xml.etree import ElementTree

import pytest

from skepticrl.agents import compare
from skepticrl.agents.batch import _settings, report_directory
from skepticrl.agents.prompts import PROMPTS
from skepticrl.agents.study import BASE_URL, REVISION
from skepticrl.evaluation.comparison_report import write_comparison


def audited_runs(root, monkeypatch, suite="pilot"):
    # One triplet and one task from each other track per strategy.
    cases = [
        ("paired", "clean"),
        ("paired", "truncation"),
        ("paired", "unrecoverable"),
        ("observable", "conflict"),
        ("deployment", "clean"),
    ]
    runs = {}
    by_path = {}
    for label, cfg in compare._plan(suite, "vllm").items():
        directory = report_directory(root, cfg)
        directory.mkdir(parents=True)
        (directory / "run.json").touch()
        prompts = list(PROMPTS) if cfg.prompt == "all" else [cfg.prompt]
        rows = [
            {
                "policy": p,
                "task_id": str(i),
                "track": track,
                "fault": fault,
                "group_id": "group" if track == "paired" else None,
                "op": "count",
                "risk": 0.1,
                "success": False,
                "outcome": "wrong_answer",
                "error": None,
                "reward": -1,
                "cost": cost,
                "actions": ["submit_answer"],
                "format_errors": 0,
                "truncations": 0,
                "prompt_tokens": 12,
                "completion_tokens": 8,
            }
            for cost, p in enumerate(prompts, start=1)
            for i, (track, fault) in enumerate(cases)
        ]
        cfg = replace(
            cfg, revision=REVISION, base_url=BASE_URL if label != "Base" else cfg.base_url
        )
        settings = _settings(cfg, {}, rows[: len(cases)])
        if label == "Base":
            del settings["guidance"], settings["tool_version"]
        by_path[directory] = runs[label] = {
            "rows": rows,
            "prompts": prompts,
            "settings": settings,
            "config_sha256": f"config-{label}",
            "episodes_sha256": f"episodes-{label}",
        }

    monkeypatch.setattr(compare, "load_audited_run", lambda directory, root: by_path[directory])
    return runs


def test_pilot_compares_all_three_arms_on_standard_and_keeps_task_details(tmp_path, monkeypatch):
    runs = audited_runs(tmp_path, monkeypatch)
    runs["AB"]["rows"][0].update(success=True, outcome="correct_answer", reward=1)
    result = compare.compare_runs(tmp_path, "pilot", "vllm", seed=13, resamples=0)
    assert result["bootstrap_seed"] == 13 and result["resamples"] == 0
    assert list(result["prompts"]) == ["standard"]
    standard = result["prompts"]["standard"]
    assert [(p["left"], p["right"], p["wins"]) for p in standard["pairs"]] == [
        ("A", "B", 0),
        ("A", "AB", 1),
        ("B", "AB", 1),
    ]
    assert len(standard["tasks"]) == 5
    assert standard["tasks"][0]["arms"]["AB"]["actions"] == ["submit_answer"]
    assert standard["tasks"][0]["arms"]["AB"]["success"]
    assert result["sources"]["B"]["episodes_sha256"] == "episodes-B"


def test_report_export_keeps_full_precision_and_pairs(tmp_path, monkeypatch):
    runs = audited_runs(tmp_path, monkeypatch)
    runs["AB"]["rows"][0].update(success=True, outcome="correct_answer", reward=1)
    result = compare.compare_runs(tmp_path, "pilot", "vllm", resamples=30)
    out = tmp_path / "reports"
    report = write_comparison(out, result)
    assert not (out / "frozen-config.json").exists()
    assert json.loads((out / "comparison.json").read_text()) == result
    ElementTree.parse(out / "success-cost.svg")
    assert "AB − A | 1 | 0" in report.read_text() and "95%" in report.read_text()
    with (out / "summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [r["arm"] for r in rows] == ["A", "B", "AB"]
    assert rows[-1]["success_rate_numerator"] == "1"
    assert rows[-1]["expected_utility_low"] == "-1.0"
    assert rows[0]["verification_rate"] == ""
    with (out / "tasks.csv").open() as file:
        tasks = list(csv.DictReader(file))
    assert len(tasks) == 5
    assert tasks[0]["AB_success"] == "True" and tasks[0]["B_success"] == "False"
    assert tasks[0]["AB_actions"] == "submit_answer"


def test_frozen_baseline_requires_explicit_choice_and_unchanged_evidence(tmp_path, monkeypatch):
    audited_runs(tmp_path, monkeypatch)
    result = compare.compare_runs(tmp_path, "pilot", "vllm", resamples=0)
    out = tmp_path / "reports"
    report = write_comparison(out, result, freeze="B")
    assert "95%" not in report.read_text()
    frozen = out / "frozen-config.json"
    choice = json.loads(frozen.read_text())
    assert choice["prompt"] == "standard" and choice["arm"] == "B"
    assert choice["settings"]["tool_version"] == "clarified"
    assert choice["sources"]["AB"]["episodes_sha256"] == "episodes-AB"
    write_comparison(out, result, freeze="B")
    write_comparison(out, result)
    with pytest.raises(ValueError, match="frozen"):
        write_comparison(out, result, freeze="AB")
    result["sources"]["A"]["episodes_sha256"] = "changed"
    with pytest.raises(ValueError, match="frozen"):
        write_comparison(out, result)
    assert json.loads(frozen.read_text()) == choice
    assert "changed" not in (out / "comparison.json").read_text()


@pytest.mark.parametrize(
    "backend,suite", [("mock", "pilot"), ("vllm", "smoke"), ("vllm", "history")]
)
def test_cli_refuses_to_freeze_diagnostics(tmp_path, backend, suite):
    p = argparse.ArgumentParser()
    compare.add_compare_command(p.add_subparsers())
    args = p.parse_args(
        [
            "agent-compare",
            "--backend",
            backend,
            "--suite",
            suite,
            "--freeze",
            "A",
            "--root",
            str(tmp_path),
        ]
    )
    with pytest.raises(ValueError, match="real Standard Pilot"):
        compare.compare_command(args)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("suite", ["history", "smoke"])
def test_legacy_base_survives_tunnel_change_and_prompts_stay_separate(tmp_path, monkeypatch, suite):
    audited_runs(tmp_path, monkeypatch, suite)
    result = compare.compare_runs(tmp_path, suite, "vllm", resamples=2)
    labels = ["Base", "A", "B", "C", "D"] + (["AB"] if suite == "smoke" else [])
    sources = result["sources"]
    assert list(sources) == labels and sources["Base"]["run_id"] == "qwen-v2"
    base = sources["Base"]["settings"]
    assert "guidance" not in base and "tool_version" not in base
    assert base["endpoint_sha256"] != sources["A"]["settings"]["endpoint_sha256"]
    assert sources["C"]["settings"]["guidance"] == "enhanced"
    assert sources["D"]["settings"]["enable_thinking"] is True
    assert list(result["prompts"]) == list(PROMPTS)
    for cost, stats in enumerate(result["prompts"].values(), start=1):
        assert list(stats["arms"]) == labels
        assert all(arm["mean_cost"] == cost for arm in stats["arms"].values())


@pytest.mark.parametrize("key", ["revision", "prompts_sha256", "tools_sha256", "selection_sha256"])
def test_reject_mismatched_arm_settings(tmp_path, monkeypatch, key):
    runs = audited_runs(tmp_path, monkeypatch)
    runs["B"]["settings"][key] = "changed"
    with pytest.raises(ValueError, match=f"qwen-2c-tools.*{key}"):
        compare.compare_runs(tmp_path, "pilot", "vllm")


def test_require_complete_prompt_matrix(tmp_path, monkeypatch):
    runs = audited_runs(tmp_path, monkeypatch, "history")
    runs["C"]["prompts"].pop()
    with pytest.raises(ValueError, match="prompt matrix"):
        compare.compare_runs(tmp_path, "history", "vllm")


@pytest.mark.parametrize(
    "key,value,error",
    [("revision", "unspecified", "recorded model revision"), ("guidance", "enhanced", "guidance")],
)
def test_legacy_defaults_do_not_override_invalid_settings(tmp_path, monkeypatch, key, value, error):
    runs = audited_runs(tmp_path, monkeypatch, "history")
    runs["Base"]["settings"][key] = value
    with pytest.raises(ValueError, match=error):
        compare.compare_runs(tmp_path, "history", "vllm")


def test_missing_ab_fails_before_any_replay(tmp_path, monkeypatch):
    audited_runs(tmp_path, monkeypatch)
    cfg = compare._plan("pilot", "vllm")["AB"]
    (report_directory(tmp_path, cfg) / "run.json").unlink()
    monkeypatch.setattr(compare, "load_audited_run", lambda *args: pytest.fail("unexpected replay"))
    with pytest.raises(ValueError, match="Missing completed run.*qwen-2c-ab"):
        compare.compare_runs(tmp_path, "pilot", "vllm")


def test_no_mock_history():
    with pytest.raises(ValueError, match="vllm"):
        compare._plan("history", "mock")
