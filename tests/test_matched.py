"""Check policy comparisons without contacting a model or distributing trajectories."""

import argparse
import json
from dataclasses import replace

import pytest

from skepticrl.agents import matched
from skepticrl.agents.batch import RunConfig, _settings, report_directory
from skepticrl.agents.study import REVISION, study_runs
from skepticrl.evaluation.runner import run_dir
from skepticrl.grader import Outcome
from skepticrl.policies import POLICIES


def saved_runs(root, monkeypatch, profile="pilot", backend="vllm"):
    cfg = study_runs(profile, backend)["AB"]
    if backend == "vllm":
        cfg = replace(cfg, revision=REVISION)
    ab_dir = report_directory(root, cfg)
    for path in ab_dir, run_dir(root, "dev", False, "all"):
        path.mkdir(parents=True)
        (path / "run.json").touch()
    cases = [
        ("paired", "clean"),
        ("paired", "truncation"),
        ("paired", "unrecoverable"),
        ("observable", "conflict"),
        ("deployment", "clean"),
        ("deployment", "stale"),
    ]
    rows = [
        {
            "policy": "standard",
            "task_id": f"private-{i}",
            "split": "dev",
            "track": track,
            "group_id": "family" if track == "paired" else None,
            "fault": fault,
            "budget": 20,
            "risk": 0.1,
            "op": "sum",
            "outcome": Outcome.ABSTAIN if fault == "unrecoverable" else Outcome.ANSWER,
            "success": True,
            "reward": 0.5 if track == "deployment" else 0.9,
            "cost": 3,
        }
        for i, (track, fault) in enumerate(cases)
    ]
    # Every rule has an extra task outside this cohort and the opposite row order.
    rules = [
        dict(r, policy=policy)
        for policy in POLICIES
        for r in [dict(rows[-1], task_id="excluded", reward=-1), *reversed(rows)]
    ]
    rows[2].update(outcome=Outcome.PREMATURE, success=False, reward=0)
    rows[-1].update(outcome=Outcome.WRONG, success=False, reward=-1)
    dataset = {"sha256": "dev-sha"}
    run = {
        "settings": _settings(cfg, dataset, rows),
        "prompts": ["standard"],
        "rows": rows,
        "episodes_sha256": "episode-sha",
        "config_sha256": "config-sha",
    }

    def load(path, base):
        assert (path, base) == (ab_dir, root)
        return run

    def scripts(base, split, policy):
        assert (base, split, policy) == (root, "dev", "all")
        return dataset, rules

    monkeypatch.setattr(matched, "load_audited_run", load)
    monkeypatch.setattr(matched, "read_run", scripts)
    monkeypatch.setattr(RunConfig, "client", lambda *args: pytest.fail("unexpected inference"))
    return run, rules


def test_matched_retains_complete_triplets_and_uses_realized_faults(tmp_path, monkeypatch):
    saved_runs(tmp_path, monkeypatch)
    result = matched.compare_matched(tmp_path, resamples=50)
    assert list(result["arms"]) == [*POLICIES, "AB"]
    assert len(result["pairs"]) == 5
    ab = result["arms"]["AB"]
    assert ab["n"] == 6 and ab["n_deployment"] == 2
    assert result["vs_direct_by_track"]["deployment"]["losses"] == 1
    assert result["vs_direct_by_track"]["paired"]["losses"] == 1
    assert result["vs_direct_by_track"]["observable"]["wins"] == 0
    assert ab["expected_utility"] == -0.25 and ab["success_rate"] == 4 / 6
    assert ab["sampled_clean_success"] == 1
    for key in ("pdsr", "sampled_fault_success", "abstention_recall"):
        assert ab["counts"][key] == {"numerator": 0, "denominator": 1}
    for rule, pair in zip(POLICIES, result["pairs"], strict=True):
        assert result["arms"][rule]["expected_utility"] == 0.5
        assert (pair["left"], pair["right"]) == (rule, "AB")
        assert (pair["wins"], pair["losses"]) == (0, 2)
        assert pair["ci95"]["pdsr"] == [-1.0, -1.0]
        assert pair["delta"]["expected_utility"] == -0.75


@pytest.mark.parametrize("field", ["budget", "risk", "group_id", "op", "task_id", "fault"])
def test_rejects_nonmatching_script_rows(tmp_path, monkeypatch, field):
    _, rules = saved_runs(tmp_path, monkeypatch)
    rules[1][field] = "changed"
    with pytest.raises(ValueError, match="Mismatched"):
        matched.compare_matched(tmp_path)


@pytest.mark.parametrize("field", ["prompts_sha256", "revision", "tool_version", "seed"])
def test_rejects_ab_drift(tmp_path, monkeypatch, field):
    run, _ = saved_runs(tmp_path, monkeypatch)
    run["settings"][field] = "changed"
    with pytest.raises(ValueError, match=field):
        matched.compare_matched(tmp_path)


def test_matched_offline_cli_only_writes_aggregates(tmp_path, monkeypatch):
    saved_runs(tmp_path, monkeypatch, profile="remaining", backend="mock")
    p = argparse.ArgumentParser()
    matched.add_matched_command(p.add_subparsers())
    out = tmp_path / "report"
    args = p.parse_args(
        [
            "matched",
            "--root",
            str(tmp_path),
            "--out",
            str(out),
            "--backend",
            "mock",
            "--profile",
            "remaining",
            "--resamples",
            "0",
        ]
    )
    matched.matched_command(args)
    md = (out / "matched.md").read_text()
    raw = (out / "matched.json").read_text()
    assert "Offline mock" in md and "AB − adaptive_plus" in md and "95%" not in md
    assert json.loads(raw)["sources"]["AB"]["run_id"] == "qwen-2e-ab"
    for private in ("private-", "endpoint_sha256", "prompt_tokens", "format_errors", "task_id"):
        assert private not in raw + md


def test_requires_completed_inputs_before_reporting(tmp_path):
    with pytest.raises(ValueError, match="Missing completed AB"):
        matched.compare_matched(tmp_path)
    assert not list(tmp_path.iterdir())
