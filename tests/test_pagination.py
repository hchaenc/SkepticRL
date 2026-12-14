"""Exercise the separate six-cell diagnostic without a model server."""

import argparse
import json
from copy import deepcopy

import pytest

from skepticrl.agents import pagination
from skepticrl.agents.batch import RunConfig, pilot_cases
from skepticrl.agents.prompts import initial_messages
from skepticrl.agents.study import study_runs
from skepticrl.benchmark.generator import cases
from skepticrl.benchmark.store import _snapshot, split_path
from skepticrl.env import make
from skepticrl.evaluation.pagination import page_metrics, primary_progress
from skepticrl.models.base import BackendError


def invoke(root, *options):
    parser = argparse.ArgumentParser()
    pagination.add_pagination_command(parser.add_subparsers())
    args = parser.parse_args(["pagination", "--root", str(root), "--resamples", "32", *options])
    pagination.pagination_command(args)


def test_dry_run_is_read_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RunConfig, "client", lambda *a: pytest.fail("unexpected client"))
    invoke(tmp_path, "--backend", "vllm", "--dry-run")
    output = capsys.readouterr().out
    assert "180 episodes" in output and "Standard AB" in output
    assert not list(tmp_path.iterdir())


def test_public_messages_only_describe_the_valid_fee_exception():
    task = make().reset()
    ordinary = initial_messages(task, "standard", guidance="pagination")
    task.update(primary_continuation_cost=0, page_size=50, group_id="secret")
    matched = initial_messages(task, "standard", guidance="pagination")
    assert ordinary[1] == matched[1] and "secret" not in str(matched)
    assert "valid primary next_cursor is free" in matched[0]["content"]
    assert "free" not in ordinary[0]["content"]
    with pytest.raises(ValueError):
        initial_messages({**task, "primary_continuation_cost": False}, "standard")


def test_primary_completion_and_first_receipt_have_distinct_denominators():
    def read(source, cursor):
        return {"action": {"name": source}, "observation": {"handle": "h", "next_cursor": cursor}}

    primary = read("query_orders", None)
    partial = read("query_orders", "orders:50")
    backup = read("query_replica", "replica:100")
    blocked = {"action": {"name": "query_replica"}, "observation": {"error": "insufficient_budget"}}
    assert primary_progress([partial, blocked]) == {
        "primary_complete": False,
        "first_replica": "none",
    }
    assert primary_progress([partial, primary, backup]) == {
        "primary_complete": True,
        "first_replica": "after",
    }
    assert primary_progress([backup, primary, backup]) == {
        "primary_complete": True,
        "first_replica": "before",
    }


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    # Only materialize the 30 snapshots used here. Full manifest validation is tested separately.
    root = tmp_path_factory.mktemp("triplets")
    records = [vars(c) for c in cases("dev")]
    for case in pilot_cases(records):
        if case["track"] == "paired":
            case["snapshot_sha256"] = _snapshot(make(**case["options"]))
    split_path(root, "dev", False).mkdir(parents=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pagination, "load_split", lambda *a: ({"split": "dev"}, records))
        return pagination._prepare_matrix(root, study_runs("pilot", "mock")["AB"], False)


def test_resume_replay_and_cell_integrity(tmp_path, monkeypatch, matrix):
    monkeypatch.setattr(pagination, "_prepare_matrix", lambda *a: matrix)
    episode = pagination._episode
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise BackendError("interrupted")
        return episode(*args, **kwargs)

    monkeypatch.setattr(pagination, "_episode", interrupt)
    directory = tmp_path / "comparisons/mock/pagination"
    metrics = directory / "metrics.json"
    with pytest.raises(BackendError, match="Rerun to resume"):
        invoke(tmp_path, "--workers", "1")
    assert len(list((directory / "checkpoints").rglob("*.json"))) == 2
    assert not metrics.exists()
    with pytest.raises(ValueError, match="Missing pagination checkpoint"):
        invoke(tmp_path, "--replay")
    invoke(tmp_path)
    assert calls == 181
    raw = metrics.read_bytes()
    result = json.loads(raw)
    assert result["episodes"] == 180 and result["backend"] == "mock"
    assert b"task_id" not in raw and b"messages" not in raw
    assert result["cells"]["per_page"]["50"]["primary_complete"] == 30
    assert result["vs_100"]["per_page"]["50"]["ci95"]["mean_cost"] == [1, 1]
    assert result["vs_100"]["matched"]["50"]["ci95"]["mean_cost"] == [0, 0]
    for billing in ("per_page", "matched"):
        assert result["vs_100"][billing]["150"]["changed_actions"] == 0
        assert result["cells"][billing]["100"]["n_groups"] == 10
        assert result["cells"][billing]["50"]["behavior"]["page_followup_rate"] == 1
    monkeypatch.setattr(RunConfig, "client", lambda *a: pytest.fail("unexpected client"))
    invoke(tmp_path, "--replay")
    assert metrics.read_bytes() == raw
    cache = directory / "checkpoints"
    path = next((cache / "per_page-100").glob("*.json"))
    path.write_bytes((cache / "per_page-150" / path.name).read_bytes())
    with pytest.raises(ValueError, match="Invalid episode checkpoint"):
        invoke(tmp_path, "--replay")


def test_paired_draws_keep_triplets_and_reject_budget_drift(matrix):
    _, jobs = matrix
    arms = {}
    cfg = study_runs("pilot", "mock")["AB"]
    client = cfg.client("standard", None)
    for case, billing, size, env in jobs:
        item = pagination._episode(case, "standard", cfg, client, env=env)
        row = item["row"]
        row.update(primary_complete=True, first_replica="none", actions_sha256="same")
        if size == 50 and row["fault"] == "clean":
            row["behavior"]["replica_read_rate"] = True
            row["first_replica"] = "after"
        arms.setdefault((billing, size), []).append(row)
    results = page_metrics(arms, resamples=100)
    sample = results["vs_100"]["matched"]["50"]
    assert sample["replica_gains"] == 10 and sample["replica_losses"] == 0
    # Exactly one change in every triplet gives the same rate in every paired draw.
    assert sample["ci95"]["replica_read_rate"] == pytest.approx([1 / 3, 1 / 3])
    broken = deepcopy(arms)
    broken["matched", 50][0]["budget"] += 1
    with pytest.raises(ValueError, match="budgets"):
        page_metrics(broken)
    with pytest.raises(ValueError, match="Incomplete"):
        page_metrics({})
