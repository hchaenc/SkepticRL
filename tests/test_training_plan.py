"""A preview is cheap. A saved plan must be reproducible and solvable."""

import json
import sys

import pytest

from skepticrl.benchmark import store
from skepticrl.cli import main
from skepticrl.training.plan import prepare_plan


def test_cli_preview_is_offline_without_ledger_builds(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(store, "_audit", lambda *_: pytest.fail("preview started a replay"))
    monkeypatch.setattr(sys, "argv", ["skepticrl", "training-plan", "--mode", "sft"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["groups"] == {"clean": 40, "recoverable": 40, "unrecoverable": 40}
    assert result["n"] == 120 and "reference_passed" not in result
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["sft", "rl"])
def test_private_plan_replays_and_preserves_the_original_bytes(tmp_path, mode):
    out = tmp_path / "private"
    summary = prepare_plan(mode, 12, offset=18, out=out)
    data = (out / "cases.jsonl").read_bytes()
    assert summary["sha256"] == store.digest(data) and summary["reference_passed"] == 12
    assert json.loads((out / "manifest.json").read_bytes()) == summary
    assert sum(summary["groups"].values()) == sum(summary["faults"].values()) == 12
    cases = list(map(json.loads, data.splitlines()))
    assert len(cases) == 12
    for record in cases:
        task = store.open_case(record).reset()
        assert {"fault", "task_id", "seed", "track", "options"}.isdisjoint(task)
        if mode == "rl":
            assert record["options"]["fault"] == "sample"
    assert prepare_plan(mode, 12, offset=18, out=out) == summary
    with pytest.raises(ValueError, match="Existing plan"):
        prepare_plan(mode, 12, offset=19, out=out)
    assert data == (out / "cases.jsonl").read_bytes()


def test_failed_reference_does_not_create_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "run_policy", lambda *_: {"info": {"success": False}})
    with pytest.raises(ValueError, match="Reference cannot solve"):
        prepare_plan("sft", 3, out=tmp_path / "failed")
    assert not list(tmp_path.iterdir())
