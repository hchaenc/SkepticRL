"""Exercise the Week 2C.3 matrix without making any HTTP requests."""

import argparse
import json

import pytest

from skepticrl.agents import study
from skepticrl.models.base import BackendError
from skepticrl.models.mock import MockBackend


def invoke(root, *options):
    parser = argparse.ArgumentParser()
    study.add_study_command(parser.add_subparsers())
    args = parser.parse_args(["agent-study", "--root", str(root), *options])
    study.study_command(args)


def test_dry_run_plans_all_366_episodes_without_writes(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("A dry run must not create an evaluation")

    monkeypatch.setattr(study, "evaluate_agents", unexpected)
    monkeypatch.setenv("SKEPTICRL_API_KEY", "private-value")
    invoke(tmp_path, "--dry-run", "--backend", "vllm")
    out = capsys.readouterr().out
    assert "366 Dev episodes" in out and "private-value" not in out
    assert out.count("100 episodes") == 3 and out.count("66 episodes") == 1
    assert "thinking off" in out
    assert not list(tmp_path.iterdir())


def test_live_plan_pins_one_model_and_changes_only_the_planned_settings(tmp_path, monkeypatch):
    plans = []

    def inspect(root, cfg, *, api_key, resamples, progress):
        assert root == tmp_path and resamples == 20
        assert cfg.backend == "vllm" and cfg.workers == 2
        assert cfg.base_url == "http://127.0.0.1:8001/v1"
        assert cfg.model == "Qwen/Qwen3-4B"
        assert cfg.revision == "1cfa9a7208912126459214e8b04321603b3df60c"
        assert cfg.traces and not cfg.enable_thinking
        assert (cfg.max_tokens, cfg.seed, cfg.format_retries) == (512, 42, 2)
        plans.append((cfg.profile, cfg.run_id, cfg.prompt, cfg.guidance, cfg.tool_version))
        return root / "report.md"

    monkeypatch.setattr(study, "evaluate_agents", inspect)
    invoke(tmp_path, "--backend", "vllm", "--resamples", "20")
    assert plans == [
        ("smoke", "qwen-2c-ab", "all", "pagination", "clarified"),
        ("pilot", "qwen-2c-pages", "standard", "pagination", "baseline"),
        ("pilot", "qwen-2c-tools", "standard", "baseline", "clarified"),
        ("pilot", "qwen-2c-ab", "standard", "pagination", "clarified"),
    ]
    dirs = study.study_directories(tmp_path, "pilot", "vllm")
    assert list(dirs) == ["A", "B", "AB"]
    for path, (_, run_id, prompt, *_) in zip(dirs.values(), plans[1:], strict=True):
        assert path == tmp_path / "v0.1/full/agents/dev/pilot/vllm" / run_id / prompt


def test_smoke_defaults_to_offline_and_resumes(tmp_path, monkeypatch, capsys):
    options = ("--stage", "smoke", "--resamples", "0")
    invoke(tmp_path, *options)
    assert "66/66" in capsys.readouterr().err
    dirs = study.study_directories(tmp_path, "smoke", "mock")
    assert list(dirs) == ["AB"]
    report = dirs["AB"]
    run = json.loads((report / "run.json").read_bytes())
    assert run["episodes"] == 66 and "traces.jsonl.gz" in run["sha256"]
    assert run["prompts"] == ["standard", "verify", "double_pass"]
    assert not list(tmp_path.rglob("pilot"))

    def unexpected(*args, **kwargs):
        pytest.fail("A complete study must reuse checkpoints")

    monkeypatch.setattr(MockBackend, "generate", unexpected)
    invoke(tmp_path, *options)


def test_pilot_interrupt_stops_before_ab(tmp_path, monkeypatch):
    calls = []

    def interrupt(root, cfg, **kwargs):
        assert cfg.profile == "pilot"
        calls.append(cfg.run_id)
        if len(calls) == 2:
            raise BackendError("connection lost")
        return root / "report.md"

    monkeypatch.setattr(study, "evaluate_agents", interrupt)
    with pytest.raises(ValueError, match="pilot B.*connection lost"):
        invoke(tmp_path, "--stage", "pilot")
    assert calls == ["qwen-2c-pages", "qwen-2c-tools"]


def test_remaining_is_opt_in_and_keeps_the_reviewed_ab_settings(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    calls = []

    def inspect(root, cfg, **kwargs):
        calls.append(cfg)
        return root / "report.md"

    monkeypatch.setattr(study, "evaluate_agents", inspect)
    invoke(tmp_path, "--stage", "remaining", "--backend", "vllm")
    pilot = study.study_runs("pilot", "vllm")["AB"]
    assert calls == [
        replace(
            pilot,
            profile="remaining",
            run_id="qwen-2e-ab",
            base_url=study.BASE_URL,
            revision=study.REVISION,
            workers=2,
        )
    ]
    assert "800 Dev episodes" in capsys.readouterr().out
    with pytest.raises(ValueError, match="frozen"):
        invoke(tmp_path, "--stage", "remaining", "--backend", "vllm", "--revision", "other")
    assert len(calls) == 1


@pytest.mark.parametrize("args", [("--workers", "0"), ("--resamples", "1"), ("--resamples", "-5")])
def test_reject_invalid_study_settings_before_writing(tmp_path, args):
    with pytest.raises(ValueError):
        invoke(tmp_path, *args)
    assert not list(tmp_path.iterdir())


def test_reference_only_plans_one_pinned_ab_pilot(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    def inspect(root, cfg, **kwargs):
        planned.append(cfg)
        return root / "report.md"

    planned = []
    monkeypatch.setattr(study, "evaluate_agents", inspect)
    options = ("--stage", "reference", "--backend", "vllm")
    invoke(tmp_path, *options, "--dry-run")
    out = capsys.readouterr().out
    assert "100 Dev episodes" in out and "800 Dev" not in out
    assert "Qwen/Qwen3-32B" in out and "9216db5781bf21249d130ec9da846c4624c16137" in out
    assert not planned and not list(tmp_path.iterdir())
    invoke(tmp_path, *options)
    pilot = study.study_runs("pilot", "vllm")["AB"]
    assert planned == [
        replace(
            pilot,
            model="Qwen/Qwen3-32B",
            revision=study.REFERENCE_REVISION,
            base_url="http://127.0.0.1:8002/v1",
            workers=2,
            run_id="qwen-2e-32b-ab",
        )
    ]
    with pytest.raises(ValueError, match="frozen"):
        invoke(tmp_path, *options, "--revision", study.REVISION)
    assert len(planned) == 1


def test_reference_preflight_uses_the_same_settings_and_never_writes(tmp_path, monkeypatch, capsys):
    from skepticrl.models.vllm import VLLMBackend

    def generate(client, messages, tools, *, max_tokens, seed):
        assert client.model == study.REFERENCE_MODEL and client._port == 8002
        assert client._verify_model and not client.enable_thinking
        assert max_tokens == 512
        return MockBackend("standard").generate(messages, tools, max_tokens=max_tokens, seed=seed)

    monkeypatch.setattr(VLLMBackend, "generate", generate)
    invoke(tmp_path, "--stage", "reference", "--preflight", "--backend", "vllm")
    result = json.loads(capsys.readouterr().out)
    assert result["fixture"] == "pagination" and result["outcome"] == "correct_answer"
    assert result["revision"] == study.REFERENCE_REVISION
    assert (result["prompt"], result["guidance"], result["tool_version"]) == (
        "standard",
        "pagination",
        "clarified",
    )
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="reference"):
        invoke(tmp_path, "--stage", "pilot", "--preflight")
