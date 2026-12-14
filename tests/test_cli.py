import json
import sys

from skepticrl import cli, make


def test_exported_trace_replays(monkeypatch, tmp_path):
    path = tmp_path / "traces" / "steps.json"
    monkeypatch.setattr(sys, "argv", ["skepticrl", "demo", "--steps", "--trace", str(path)])
    cli.main()
    trace = json.loads(path.read_text())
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
