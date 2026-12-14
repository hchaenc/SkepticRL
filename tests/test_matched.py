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


def _both_models(tmp_path, monkeypatch):
    from copy import deepcopy

    from skepticrl.agents.study import REFERENCE_MODEL, reference_config

    baseline, rules = saved_runs(tmp_path, monkeypatch)
    for row in baseline["rows"]:
        row.update(
            behavior={
                "count_check_rate": False,
                "freshness_check_rate": False,
                "replica_read_rate": False,
            },
            format_errors=0,
            truncations=0,
            abstained=False,
            prompt_tokens=200,
            completion_tokens=10,
        )
    baseline["rows"][-1]["risk"] = 0.5
    baseline["rows"][-1]["behavior"]["replica_read_rate"] = True
    # Keep the matched script fixture in sync with the two declared risk bands.
    for row in rules:
        if row["task_id"] == baseline["rows"][-1]["task_id"]:
            row["risk"] = 0.5
    large = deepcopy(baseline)
    cfg = reference_config("vllm", REFERENCE_MODEL)
    out = report_directory(tmp_path, cfg)
    out.mkdir(parents=True)
    (out / "run.json").touch()
    large["settings"] = _settings(cfg, baseline["settings"]["dataset"], large["rows"])
    large["rows"][-1].update(success=True, outcome=Outcome.ANSWER, reward=1, format_errors=1)
    monkeypatch.setattr(
        matched, "load_audited_run", lambda path, root: large if path == out else baseline
    )
    return large


def test_reference_pilot_is_paired_and_aggregated_without_page_data(tmp_path, monkeypatch):
    from skepticrl.agents import reference

    _both_models(tmp_path, monkeypatch)
    parser = argparse.ArgumentParser()
    reference.add_reference_command(parser.add_subparsers())
    args = parser.parse_args(
        ["reference-report", "--pilot-only", "--root", str(tmp_path), "--resamples", "20"]
    )
    reference.reference_command(args)
    out = tmp_path / "comparisons/vllm/qwen3-32b"
    raw = (out / "pilot.json").read_text()
    report = (out / "pilot.md").read_text()
    result = json.loads(raw)
    assert "pagination" not in result and not (out / "reference.md").exists()
    assert list(result["pilot"]["arms"]) == [*POLICIES, "4B", "32B"]
    diff = result["pilot"]["pairs"][-1]
    assert (diff["left"], diff["right"], diff["wins"], diff["losses"]) == ("4B", "32B", 1, 0)
    assert diff["delta"]["expected_utility"] == 1
    diag = result["pilot"]["diagnostics"]["32B"]
    assert diag["tail"]["extra_evidence"] == 1 and diag["core"]["extra_evidence"] == 0
    assert diag["counts"]["conditional_decision_success"]["denominator"] == 5
    assert "32B − 4B" in report
    for private in ("private-", "task_id", "endpoint_sha256", "messages", "api_key"):
        assert private not in raw + report


@pytest.mark.parametrize(
    "field", ["model", "revision", "prompts_sha256", "selection_sha256", "tools_sha256"]
)
def test_reference_drift_rejected_before_reporting(tmp_path, monkeypatch, field):
    from skepticrl.agents import reference

    large = _both_models(tmp_path, monkeypatch)
    large["settings"][field] = "wrong"
    with pytest.raises(ValueError, match=field):
        reference.compare_reference(tmp_path, pilot_only=True)
    assert not (tmp_path / "comparisons").exists()


def test_reference_check_needs_only_baseline_and_writes_nothing(tmp_path, monkeypatch):
    from skepticrl.agents import reference

    saved_runs(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(
        reference, "verified_pagination", lambda root, cfg, resamples: seen.append(cfg.model)
    )
    reference.compare_reference(tmp_path, check=True)
    assert seen == [RunConfig.model]
    with pytest.raises(ValueError, match="Missing completed AB"):
        reference.compare_reference(tmp_path)
    assert not (tmp_path / "comparisons").exists()
