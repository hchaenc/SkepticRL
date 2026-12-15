"""CPU-only protocol, resumption and integrity tests for the exploration runner."""

import argparse
import gzip
import json
from collections import Counter

import pytest

from skepticrl.agents import batch, sft_explore
from skepticrl.benchmark.store import digest, encode, load_split
from skepticrl.models.vllm import VLLMBackend


def _run(root, *options):
    parser = argparse.ArgumentParser()
    sft_explore.add_explore_command(parser.add_subparsers())
    args = parser.parse_args(
        ["sft-explore", "--root", str(root), "--out", str(root / "report"), *options]
    )
    sft_explore.explore_command(args)


def _private(root):
    return next((root / "exploration" / "mock" / "smoke").iterdir())


def _offline(*args, **kwargs):
    pytest.fail("No inference allowed")


def test_size_both_arms_offline_on_the_exact_dev_complement(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(batch.RunConfig, "client", _offline)
    _run(tmp_path, "--plan", "--backend", "vllm", "--profile", "remaining")
    plan = json.loads(capsys.readouterr().out)
    assert plan["tasks_by_track"] == {"deployment": 450, "paired": 270, "observable": 80}
    assert plan["arms"] == ["full", "selective"]
    assert (
        plan["pilot_criteria_sha256"]
        == "3c93d51f267dd885384303038f81cf224605dc189725b5ba9a0f7b1c3225ed6e"
    )
    assert plan["weighted_fallback"]["optional_weight"] == 0.2
    assert (
        plan["weighted_fallback_sha256"]
        == digest(encode(plan["weighted_fallback"]))
        == "ff4f1a8d4873bf31acab59e32d0fde08b365bfe18754132bb813ca72d5eb5295"
    )
    assert plan["rollouts_per_arm"] == 6400 and plan["rollouts_total"] == 12800
    assert (
        plan["selection_sha256"]
        == "859108352fecf80ab01e4bf5ca986ac6fe1ba4c4de165af90cd4aa14cce00a62"
    )
    assert (
        plan["seed_schedule_sha256"]
        == "9d329698179669245ca62a83c9f7b78b427d3179841ea461caa9a3424c4c19f0"
    )
    assert plan["temperature"] == 0.7 and plan["top_p"] == 1.0
    assert plan["enable_thinking"] is False
    assert plan["launch_sha256"] is None
    assert not (tmp_path / "exploration").exists()
    assert not (tmp_path / "report").exists()
    for arm, count in (("matched", 16400), ("all", 19200), ("base-deployment", 3600)):
        _run(tmp_path, "--plan", "--backend", "vllm", "--profile", "remaining", "--arm", arm)
        summary = json.loads(capsys.readouterr().out)
        assert summary["rollouts_total"] == count
        assert summary["workers"] == 4
        assert summary["deployment_seeds_sha256"] == plan["deployment_seeds_sha256"]
        assert summary["deployment_sha256"] == plan["deployment_sha256"]
        if arm == "matched":
            assert summary["rollouts_by_arm"] == {"base": 3600, "full": 6400, "selective": 6400}


@pytest.mark.parametrize(
    "options, message",
    [
        (["--backend", "vllm", "--collect"], "--base-url"),
        (["--backend", "vllm", "--base-url", "http://localhost", "--collect"], "--checkpoints"),
        (["--backend", "vllm"], "--launch"),
        (["--backend", "vllm", "--plan", "--base-url", "http://localhost"], "Only vLLM"),
        (["--arm", "full"], "fixture"),
        (["--workers", "0"], "workers"),
    ],
)
def test_no_implicit_model_or_inference(options, message, tmp_path, monkeypatch):
    monkeypatch.setattr(batch.RunConfig, "client", _offline)
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, *options)


def test_interrupt_mid_task_and_resume_then_replay_without_inference(tmp_path, monkeypatch):
    episode = batch._episode
    calls = []

    def interrupt(case, prompt, cfg, backend, **kwargs):
        if len(calls) == 5:
            raise ConnectionError
        return record(case, prompt, cfg, backend, **kwargs)

    def record(case, prompt, cfg, backend, **kwargs):
        assert (prompt, cfg.guidance, cfg.tool_version) == ("standard", "pagination", "clarified")
        calls.append((case["task_id"], kwargs["sampling_seed"]))
        return episode(case, prompt, cfg, backend, **kwargs)

    monkeypatch.setattr(sft_explore, "_episode", interrupt)
    with pytest.raises(ConnectionError):
        _run(tmp_path, "--collect")
    private = _private(tmp_path)
    assert len(list((private / "checkpoints").glob("*.json.gz"))) == 5
    assert not (private / "complete.json").exists()
    assert not (tmp_path / "report").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        _run(tmp_path)

    monkeypatch.setattr(sft_explore, "_episode", record)
    _run(tmp_path, "--collect", "--workers", "2")
    assert len(calls) == len(set(calls)) == 176
    assert set(Counter(task for task, _ in calls).values()) == {8}
    _, cases = load_split(tmp_path, "dev", small=True)
    siblings = [c for c in cases if c["group_id"]]
    group = [c for c in siblings if c["group_id"] == siblings[0]["group_id"]]
    schedules = [sorted(seed for task, seed in calls if task == c["task_id"]) for c in group]
    assert len(group) == 3 and schedules[0] == schedules[1] == schedules[2]

    out = tmp_path / "report"
    aggregate = (out / "exploration.json").read_bytes()
    result = json.loads(aggregate)
    assert result["weighted_fallback"] == {"status": "diagnostic_only", "eligible": None}
    fixture = result["arms"]["fixture"]
    assert fixture["status"] == "diagnostic_only" and fixture["minimum_met"] is None
    assert fixture["tracks"]["deployment"]["diversity"]["direct_and_checked"]["rate"] == 1.0
    assert result["design"]["temperature"] is None
    markdown = (out / "exploration.md").read_bytes()
    assert b"Scripted rehearsal only" in markdown
    for secret in (b"task_id", b"arguments_sha256", b"query_orders", calls[0][0].encode()):
        assert secret not in aggregate + markdown
    monkeypatch.setattr(batch.RunConfig, "client", _offline)
    _run(tmp_path)
    _run(tmp_path, "--collect")
    assert (out / "exploration.json").read_bytes() == aggregate
    assert (out / "exploration.md").read_bytes() == markdown


def test_reject_wrong_seeds_config_rehashed_traces_and_missing_slots(tmp_path, monkeypatch):
    _run(tmp_path, "--collect")
    monkeypatch.setattr(batch.RunConfig, "client", _offline)
    private = _private(tmp_path)
    config = private / "config.json"
    original = config.read_bytes()
    config.write_bytes(encode({**json.loads(original), "seed": 43}) + b"\n")
    with pytest.raises(ValueError, match="settings changed"):
        _run(tmp_path)
    config.write_bytes(original)
    path = next((private / "checkpoints").glob("*.json.gz"))
    raw = gzip.decompress(path.read_bytes())

    def rehash(data):
        del data["sha256"]
        path.write_bytes(gzip.compress(encode({**data, "sha256": digest(encode(data))})))

    data = json.loads(raw)
    data["seed"] += 1
    rehash(data)
    with pytest.raises(ValueError, match="Invalid exploration checkpoint"):
        _run(tmp_path)
    data = json.loads(raw)
    data["item"]["trace"]["trace"][0]["observation"] = {}
    rehash(data)
    with pytest.raises(ValueError, match="replay failed"):
        _run(tmp_path)
    data = json.loads(raw)
    data["item"]["row"]["latency_ms"] += 1
    rehash(data)
    with pytest.raises(ValueError, match="matrix changed"):
        _run(tmp_path)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid exploration checkpoint"):
        _run(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="missing exploration checkpoints"):
        _run(tmp_path, "--collect")


@pytest.mark.parametrize("temperature", [True, -0.1, float("inf"), float("nan")])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        VLLMBackend(base_url="http://localhost/v1", model="example", temperature=temperature)


def test_only_formal_trained_arms_can_reach_review():
    cfg = batch.RunConfig(backend="vllm", profile="remaining")
    for arm in ("full", "selective"):
        for met, status in [(False, "blocked"), (True, "review_required")]:
            result = sft_explore._assessment(
                arm, cfg, {"minimum_met": met, "manual_review_required": True}
            )
            assert result == {"status": status, "minimum_met": met, "manual_review_required": True}
    for arm in ("full", "selective"):
        assert (
            sft_explore._assessment(arm, cfg, {"minimum_met": True, "feasibility_met": True})[
                "status"
            ]
            == "ready_for_grpo_pilot"
        )
        assert (
            sft_explore._assessment(arm, cfg, {"minimum_met": False, "feasibility_met": True})[
                "status"
            ]
            == "blocked"
        )
    result = sft_explore._assessment("base", cfg, {"minimum_met": True, "feasibility_met": True})
    assert result["feasibility_met"] is None
    assert result["status"] == "diagnostic_only" and result["minimum_met"] is None


def test_fixed_grpo_contract_and_study_size(tmp_path, capsys):
    from skepticrl.training.grpo_protocol import GRPO

    assert GRPO.sha256 == "f6325ae5e537f0c2c19b8de93f6a740144cee3b189c453ddf3b3058776716b4f"
    _run(tmp_path, "--backend", "vllm", "--plan", "--smoke-study")
    study = json.loads(capsys.readouterr().out)
    assert study["rollouts_total"] == 1584
    assert [(c["temperature"], c["workers"]) for c in study["study"].values()] == [
        (0.7, 1),
        (0.7, 4),
        (1.0, 4),
    ]
    with pytest.raises(ValueError, match="requires vllm smoke"):
        _run(tmp_path, "--backend", "vllm", "--plan", "--profile", "remaining", "--smoke-study")
    with pytest.raises(ValueError, match="requires --profile remaining"):
        _run(tmp_path, "--backend", "vllm", "--plan", "--arm", "matched")
    with pytest.raises(ValueError, match="max_tokens"):
        cfg = batch.RunConfig(
            prompt="standard", guidance="pagination", tool_version="clarified", max_tokens=256
        )
        GRPO.check(cfg, batch._settings(cfg, {}, []))


def test_smoke_gpu_sampling_coverage_and_resumed_rate(tmp_path):
    from skepticrl.agents import exploration_smoke as smoke

    f = tmp_path / "gpu.jsonl"
    timing = {"start": 1000, "elapsed": 10}
    f.write_bytes(
        b"".join(
            encode({"launch_sha256": "abc", "unix_seconds": t, "memory_mib": m}) + b"\n"
            for t, m in [(999, 3000), (1001, 10), (1005, 21), (1009, 18), (1011, 3000)]
        )
    )
    samples = smoke._samples(f, "abc")
    assert smoke._peak(timing, samples) == 21
    assert smoke._peak(timing, samples[:2]) is None
    with pytest.raises(ValueError, match="launch"):
        smoke._samples(f, "def")
    metrics = {"rate": 0}
    arm = {
        "timing": {**timing, "attempts": 38, "failures": 2, "timeouts": 1, "resumed": True},
        "format": {"episode_format_error_rate": 0},
        "usage": {},
        "source": {"matrix_sha256": "a"},
        "tracks": {
            "deployment": {
                "diversity": {
                    "mixed_success_failure": metrics,
                    "direct_and_checked": metrics,
                    "nonzero_advantages": metrics,
                    "mean_reward_std": 0,
                    "mean_distinct_argument_paths": 1,
                }
            }
        },
    }
    out = smoke._measurement(arm, samples)
    assert out["episodes_per_hour"] is out["gpu_sampled_peak_mib"] is None
    assert out["failure_rate"] == 2 / 38


def test_transport_counts_timeout_and_retry(monkeypatch):
    client = VLLMBackend(
        base_url="http://localhost/v1", model="example", temperature=0.7, top_p=0.95
    )
    monkeypatch.setattr("skepticrl.models.vllm.sleep", lambda t: None)
    events = iter(
        [
            TimeoutError(),
            (503, b""),
            (
                200,
                encode(
                    {
                        "choices": [{"message": {"role": "assistant"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    }
                ),
            ),
        ]
    )

    def post(body):
        assert json.loads(body)["top_p"] == 0.95
        event = next(events)
        if isinstance(event, TimeoutError):
            raise event
        return event

    monkeypatch.setattr(client, "_post", post)
    client.generate([], [], max_tokens=1, seed=5)
    assert client.request_stats() == {"attempts": 3, "failures": 2, "timeouts": 1}
    with pytest.raises(ValueError, match="top_p"):
        VLLMBackend(base_url="http://localhost/v1", model="example", top_p=0)
