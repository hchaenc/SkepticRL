"""Cross-component tests from deterministic generation to saved reports."""

import gzip
import json
import sys
from collections import defaultdict
from dataclasses import replace

import pytest

from skepticrl import cli
from skepticrl.benchmark import store
from skepticrl.benchmark.generator import SPLITS, cases
from skepticrl.e0 import evaluate
from skepticrl.evaluation.report import write_report
from skepticrl.evaluation.runner import evaluate_split, read_run, run_dir
from skepticrl.policies import POLICIES


def test_disallow_collisions_and_pilot_seeds():
    a, b = cases("dev", small=True)[:2]
    conflicting = replace(b, options=a.options)
    with pytest.raises(ValueError, match="Seed"):
        store.check_isolation({"dev": [a], "test": [conflicting]})
    with pytest.raises(ValueError, match="reserved"):
        store.check_isolation({"test": [replace(a, options={**a.options, "seed": 3999})]})
    with pytest.raises(ValueError, match="Duplicate"):
        store.check_isolation({"dev": [a, a]})


def test_published_fingerprints_are_mandatory(tmp_path, monkeypatch):
    assert set(store.PINS) == set(SPLITS)
    monkeypatch.setattr(store, "_audit", lambda plan: b"invalid\n")
    with pytest.raises(ValueError, match="fingerprint"):
        store.prepare(tmp_path, "test")
    assert not store.split_path(tmp_path, "test", False).exists()


def test_rebuild_checks_snapshots_and_never_overwrites_drift(tmp_path, monkeypatch):
    def generate(**kwargs):
        return store.prepare(tmp_path, "dev", small=True, **kwargs)

    initial = generate()
    assert generate() == generate(validate=True) == initial
    manifest, rows = store.load_split(tmp_path, "dev", small=True)
    assert manifest == initial["dev"]
    monkeypatch.setattr(store, "_snapshot", lambda env: "drift")
    with pytest.raises(ValueError, match="Snapshot"):
        store.open_case(rows[0])
    with pytest.raises(ValueError, match="frozen"):
        generate(validate=True)
    path = store.split_path(tmp_path, "dev", True) / "cases.jsonl"
    path.write_bytes(b"edited")
    with pytest.raises(ValueError, match="checksum"):
        generate()
    assert path.read_bytes() == b"edited"


def test_reference_validation_catches_unmatched_public_input():
    group = [c for c in cases("dev", small=True) if c.track == "paired"]
    group = [c for c in group if c.group_id == group[0].group_id]
    group[0] = replace(group[0], options={**group[0].options, "count_cost": 99})
    with pytest.raises(ValueError, match="observations differ"):
        store._audit(group)


def test_end_to_end_cli_and_replay(tmp_path, monkeypatch, capsys):
    def command(*args):
        monkeypatch.setattr(sys, "argv", ["skepticrl", *args, "--root", str(tmp_path), "--small"])
        cli.main()
        return capsys.readouterr().out

    summary = json.loads(command("benchmark", "generate", "--split", "all"))
    assert set(summary) == set(SPLITS)
    assert summary["dev"]["n"] == 22
    assert json.loads(command("benchmark", "validate"))["dev"] == summary["dev"]
    command("evaluate", "--traces", "--resamples", "40")
    path = run_dir(tmp_path, "dev", True, "all")
    metrics = json.loads((path / "metrics.json").read_text())
    assert metrics["dataset"] == summary["dev"]
    results = metrics["tracks"]
    assert set(results) == {"paired", "observable", "deployment"}
    assert all(tuple(block) == POLICIES for block in results.values())
    assert results["paired"]["direct"]["pdsr"] == 0
    assert results["paired"]["verify"]["pdsr"] == 1
    assert results["paired"]["adaptive_plus"]["n_truncation_groups"] == 1
    assert results["observable"]["direct"]["recovery_rate"] == 0.5
    assert results["deployment"]["adaptive_plus"]["reward_minus_adaptive"]["ci95"]
    assert "e0_regret" not in results["deployment"]
    _, records = store.load_split(tmp_path, "dev", small=True)
    cases_by_id = {r["task_id"]: r for r in records}
    _, rows = read_run(tmp_path, "dev", "all", small=True)
    assert len(rows) == len(records) * len(POLICIES)
    with gzip.open(path / "traces.jsonl.gz", "rt") as stream:
        for line, row in zip(stream, rows, strict=True):
            log = json.loads(line)
            assert (log["task_id"], log["policy"]) == (row["task_id"], row["policy"])
            assert (
                not {"seed", "track", "fault", "group_id", "template", "answer"}
                & log["task"].keys()
            )
            assert log["trace"][-1]["reward"] == row["reward"]
            if log["policy"] == "adaptive_plus":
                env = store.open_case(cases_by_id[row["task_id"]])
                assert log["task"] == env.reset()
                for step in log["trace"]:
                    result = env.step(step["action"])
                    assert result == {key: step[key] for key in result}
    report = (path / "report.md").read_text()
    assert "Hidden faults" in report and "Observable faults" in report
    command("report", "--resamples", "40")
    assert (path / "report.md").read_text() == report

    # Only truncation groups are compatible with the analytical tree.
    trunc = next(r for r in rows if r["track"] == "paired" and r["fault"] == "truncation")
    analytical = evaluate(trunc["risk"], trunc["count_cost"], trunc["budget"])
    for name, key in (
        ("direct", "answer"),
        ("adaptive", "cost_aware"),
        ("adaptive_plus", "adaptive_plus"),
        ("replica_first", "replica_first"),
    ):
        regret = analytical["optimal"].utility - analytical[key].utility
        assert results["paired"][name]["e0_regret"] == pytest.approx(regret)

    with (path / "traces.jsonl.gz").open("ab") as archive:
        archive.write(b"damage")
    with pytest.raises(ValueError, match="archive"):
        read_run(tmp_path, "dev", "all", small=True)
    (path / "episodes.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="episode checksum"):
        read_run(tmp_path, "dev", "all", small=True)


def test_single_rule_report_excludes_unavailable_tracks(tmp_path):
    store.prepare(tmp_path, "ood", small=True)
    path = evaluate_split(tmp_path, "ood", "adaptive_plus", small=True)
    report = write_report(tmp_path, "ood", "adaptive_plus", small=True, resamples=0)
    assert report.parent == path and not (path / "traces.jsonl.gz").exists()
    assert "Sampled risk" not in report.read_text()
    _, rows = read_run(tmp_path, "ood", "adaptive_plus", small=True)
    groups = defaultdict(list)
    for row in rows:
        assert row["policy"] == "adaptive_plus"
        groups[row["group_id"]].append(row)
    assert len(groups) == 2 and all(len(group) == 3 for group in groups.values())
