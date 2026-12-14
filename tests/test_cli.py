import json
import sys

import pytest

from skepticrl import cli, make
from skepticrl.policies import POLICIES
from skepticrl.scenario import sample_training_risk


def test_exported_trace_replays(monkeypatch, tmp_path):
    path = tmp_path / "traces" / "steps.json"
    monkeypatch.setattr(sys, "argv", ["skepticrl", "demo", "--steps", "--trace", str(path)])
    cli.main()
    trace = json.loads(path.read_text())
    assert tuple(trace["runs"]) == POLICIES
    for name, events in trace["runs"].items():
        env = make(
            seed=7, visible=100, missing=20, fault="truncation", budget="tight", failure_rate=0.05
        )
        assert env.reset() == trace["task"]
        for event in events:
            frame = env.step(event["action"], generated_tokens=event["generated_tokens"])
            assert frame["observation"] == event["observation"]
            assert frame["reward"] == event["reward"]
        assert frame["info"]["success"] == (name != "direct")


def test_cli_reference_check(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["skepticrl", "check", "--groups", "2"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "matched_triplets": 2,
        "observable_cases": 4,
        "reference_episodes_passed": 10,
    }


def test_demo_training_mix_and_penalty_override(monkeypatch, tmp_path):
    path = tmp_path / "sampled.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "skepticrl",
            "demo",
            "--risk",
            "train",
            "--fault",
            "sample",
            "--penalty",
            "0.2",
            "--trace",
            str(path),
        ],
    )
    cli.main()
    task = json.loads(path.read_text())["task"]
    assert task["penalty"] == 0.2
    assert task["failure_rate"] == sample_training_risk(7)


def test_pilot_is_paired_and_reproducible(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["skepticrl", "pilot", "--episodes", "6", "--start-seed", "5"])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    cli.main()
    assert report == json.loads(capsys.readouterr().out)
    assert report["episodes"] == 6 and report["start_seed"] == 5 and report["penalty"] == 0.5
    means = report["means"]
    assert tuple(means) == POLICIES
    assert means["verify"]["success"] == 1
    delta = report["adaptive_plus_minus_adaptive"]
    assert delta["mean_reward_difference"] == pytest.approx(
        means["adaptive_plus"]["reward"] - means["adaptive"]["reward"]
    )
    assert delta["paired_standard_error"] >= 0
