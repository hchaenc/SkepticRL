"""Command-line and offline artifact checks, including malformed model output."""

import json
import sys

import pytest

from skepticrl import cli
from skepticrl.benchmark.store import digest
from skepticrl.models.base import Completion
from skepticrl.models.vllm import VLLMBackend


def invoke(monkeypatch, root, *args):
    monkeypatch.setattr(sys, "argv", ["skepticrl", "agent", "--root", str(root), *args])
    cli.main()


def test_offline_preflight_has_no_artifacts(tmp_path, monkeypatch, capsys):
    invoke(monkeypatch, tmp_path, "--preflight", "--prompt", "double_pass")
    result = json.loads(capsys.readouterr().out)
    assert result["backend"] == "mock"
    assert result["outcome"] == "correct_answer"
    assert result["actions"][-2:] == ["review", "submit_answer"]
    assert not list(tmp_path.iterdir())


def test_verify_reference_billing_and_failed_actions(tmp_path, monkeypatch, capsys):
    def generate(self, messages, tools, *, max_tokens, seed):
        assert self.compatible
        return Completion({"role": "assistant", "content": "incomplete"}, 100, 20, "length")

    monkeypatch.setattr(VLLMBackend, "generate", generate)
    monkeypatch.setenv("SKEPTICRL_API_KEY", "private-test-value")
    options = (
        "--backend",
        "compatible",
        "--model",
        "reference",
        "--prompt",
        "verify",
        "--usd-per-million",
        "2",
        "4",
        "--workers",
        "2",
        "--resamples",
        "10",
    )
    with pytest.raises(SystemExit, match="2"):
        invoke(monkeypatch, tmp_path, *options, "--preflight")
    assert "format error" in capsys.readouterr().err
    invoke(monkeypatch, tmp_path, *options)
    out = next(tmp_path.rglob("run.json")).parent
    assert not (out / "traces.jsonl.gz").exists()
    run = json.loads((out / "run.json").read_bytes())
    assert run["episodes"] == 22 and run["prompts"] == ["verify"]
    for name, checksum in run["sha256"].items():
        assert digest((out / name).read_bytes()) == checksum
    metrics = json.loads((out / "metrics.json").read_bytes())
    assert metrics["settings"]["model"] == "reference"
    usage = metrics["usage"]["verify"]
    assert usage["estimated_usd"] == pytest.approx(22 * 3 * (100 * 2 + 20 * 4) / 1e6)
    assert usage["format_errors"] == 66
    assert usage["format_retries"] == 44 and usage["truncated"] == 22
    assert metrics["format_metrics"]["verify"]["conditional_decision_success"] is None
    assert metrics["format_metrics"]["verify"]["terminal_format_error_rate"] == 1
    assert metrics["tracks"]["paired"]["verify"]["pdsr"] == 0
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"private-test-value" not in path.read_bytes()


@pytest.mark.parametrize(
    "options",
    [
        ["--run-id", "../invalid"],
        ["--workers", "0"],
        ["--format-retries", "3"],
        ["--format-retries", "-1"],
        ["--max-tokens", "-1"],
        ["--usd-per-million", "1", "2"],
        ["--resamples", "1"],
    ],
)
def test_reject_bad_arguments_before_starting(tmp_path, monkeypatch, options):
    with pytest.raises(SystemExit, match="2"):
        invoke(monkeypatch, tmp_path, *options)
    assert not list(tmp_path.iterdir())


def test_recovered_generation_is_billed_and_never_replayed_as_a_tool(tmp_path, monkeypatch, capsys):
    from skepticrl.models.mock import MockBackend

    valid = MockBackend("verify")

    def generate(self, messages, tools, *, max_tokens, seed):
        if len(messages) == 2:
            return Completion({"role": "assistant", "content": "bad reply"}, 7, 3, "length")
        assert messages[2]["role"] == "user"
        assert "bad reply" not in json.dumps(messages)
        return valid.generate(messages, tools, max_tokens=max_tokens, seed=seed)

    monkeypatch.setattr(VLLMBackend, "generate", generate)
    options = ("--backend", "vllm", "--prompt", "verify", "--format-retries", "1")
    invoke(monkeypatch, tmp_path, *options, "--preflight")
    check = json.loads(capsys.readouterr().out)
    assert check["outcome"] == "correct_answer"
    assert check["format_retries"] == 1 and check["format_recovered"]
    assert check["actions"][0] == "format_error"

    invoke(monkeypatch, tmp_path, *options, "--resamples", "0")
    out = next(tmp_path.rglob("run.json")).parent
    report = json.loads((out / "metrics.json").read_bytes())
    settings = report["settings"]
    assert settings["protocol"] == "orders-agent-v2"
    assert settings["enable_thinking"] is False and settings["temperature"] == 0
    assert settings["max_tokens"] == 512 and settings["max_generation_tokens"] == 4096
    assert settings["max_tool_calls"] == 20 and settings["max_repeats"] == 3
    assert settings["penalty"] == 0.5 and settings["format_retries"] == 1
    fmt = report["format_metrics"]["verify"]
    assert fmt["episode_format_error_rate"] == fmt["format_recovery_rate"] == 1
    assert fmt["first_attempt_validity"] == fmt["terminal_format_error_rate"] == 0
    assert fmt["conditional_decision_success"] is None
    assert fmt["overall_success_rate"] == report["tracks"]["paired"]["verify"]["pdsr"] == 1
    for row in map(json.loads, (out / "episodes.jsonl").read_bytes().splitlines()):
        assert row["first_move"] == "count_orders"
        assert row["format_errors"] == row["format_retries"] == row["truncations"] == 1
        assert row["tokens"] == row["completion_tokens"] == row["calls"] + 2
