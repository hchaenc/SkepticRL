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
from skepticrl.benchmark.store import _snapshot, digest, encode, split_path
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
    checkpoints = sorted((directory / "checkpoints").rglob("*.json"))
    hashes = [digest(encode(json.loads(p.read_bytes())["item"])) for p in checkpoints]
    assert len(hashes) == 180 and result["episodes_sha256"] == digest(encode(hashes))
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


def test_reference_model_dry_run(tmp_path, capsys):
    model = "Qwen/Qwen3-32B"
    cfg = pagination.reference_config("vllm", model)
    invoke(tmp_path, "--backend", "vllm", "--model", model, "--dry-run")
    output = capsys.readouterr().out
    assert model in output and cfg.revision in output
    assert "comparisons/vllm/qwen3-32b/pagination" in output
    assert not list(tmp_path.iterdir())


def test_reference_verified_pagination_is_offline_and_isolated(tmp_path, monkeypatch, matrix):
    # Use the existing task fixture with a synthetic client, no inference server.
    model = "Qwen/Qwen3-32B"
    cfg = pagination.reference_config("vllm", model)
    settings, jobs = matrix
    fake = RunConfig().client("standard", None)

    def prepare(root, config, replay):
        cases = {case["task_id"]: case for case, *_ in jobs}
        frozen = pagination._settings(config, settings["dataset"], list(cases.values()))
        return {**settings, **frozen, "profile": settings["profile"]}, jobs

    def connect(config, *args):
        assert config.model == model and config.revision == cfg.revision
        assert config.base_url == "http://127.0.0.1:8002/v1"
        return fake

    monkeypatch.setattr(pagination, "_prepare_matrix", prepare)
    monkeypatch.setattr(RunConfig, "client", connect)
    invoke(tmp_path, "--backend", "vllm", "--model", model)
    out = tmp_path / "comparisons/vllm/qwen3-32b/pagination"
    assert not (tmp_path / "comparisons/vllm/pagination").exists()
    expected = json.loads((out / "metrics.json").read_bytes())
    assert expected["model"] == model and expected["revision"] == cfg.revision
    report = (out / "report.md").read_text()
    assert model in report and cfg.revision in report and "Qwen3-4B" not in report
    # A stale report must be ignored. Rebuild from all 180 checkpoints without writing.
    (out / "metrics.json").write_text("{}")
    monkeypatch.setattr(RunConfig, "client", lambda *a: pytest.fail("unexpected client"))
    monkeypatch.setattr(pagination, "_save", lambda *a: pytest.fail("unexpected write"))
    replayed, arms = pagination.verified_pagination(tmp_path, cfg, 32)
    assert replayed == expected and len(arms) == 6
    unexpected = out / "checkpoints" / "unmatched.json"
    unexpected.write_text("{}")
    with pytest.raises(ValueError, match="Unexpected pagination checkpoint"):
        pagination.verified_pagination(tmp_path, cfg, 32)
    unexpected.unlink()
    config = out / "config.json"
    saved = json.loads(config.read_bytes())
    config.write_text(json.dumps({**saved, "model": "Qwen/Qwen3-4B"}))
    with pytest.raises(ValueError, match="configuration changed"):
        pagination.verified_pagination(tmp_path, cfg, 32)


def test_model_change_uses_identical_draws_across_four_cells():
    from skepticrl.evaluation.pagination import page_interaction

    def rows(offset):
        return [
            {
                "split": "dev",
                "track": "paired",
                "policy": "standard",
                "group_id": str(i),
                "task_id": f"{i}-{fault}",
                "fault": fault,
                "primary_complete": True,
                "first_replica": "none",
                "success": False,
                "cost": 2,
                "behavior": {"verification_rate": False, "replica_read_rate": j < i + offset},
            }
            for i in range(3)
            for j, fault in enumerate(("clean", "truncation", "unrecoverable"))
        ]

    # The within-model effect varies by triplet, but every triplet changes by exactly 1/3.
    base = rows(0)
    for row in base:
        row["behavior"]["replica_read_rate"] = False
    small = {("matched", 50): rows(0), ("matched", 100): base}
    large = {("matched", 50): rows(1)[::-1], ("matched", 100): base[::-1]}
    result = page_interaction(small, large, resamples=64)
    assert result["ci95"]["replica_read_rate"] == pytest.approx([1 / 3, 1 / 3])
    assert result["delta"]["replica_read_rate"] == pytest.approx(1 / 3)
    assert result["delta"]["success_rate"] == 0
    large["matched", 50][0]["task_id"] = "wrong"
    with pytest.raises(ValueError, match="identical triplets"):
        page_interaction(small, large, resamples=0)
