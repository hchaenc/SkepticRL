"""Plan checks stay available with the base installation and no model weights."""

import argparse
import json

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import sft
from skepticrl.training.qwen_tokens import EOS


def _args(*args):
    parser = argparse.ArgumentParser()
    sft.add_train_command(parser.add_subparsers())
    return parser.parse_args(["sft-train", *args])


@pytest.mark.parametrize(
    "args, why",
    [
        (["--arm", "selective"], "both arms"),
        (["--resume"], "both arms"),
        (["--mode", "train"], "explicit"),
        (["--micro-batch-size", "0"], "positive"),
    ],
)
def test_no_accidental_training(args, why):
    with pytest.raises(ValueError, match=why):
        sft.train_command(_args(*args))


def _turn(length, required):
    return {
        "input_ids": [1] * (length - 1) + [EOS],
        "prompt_length": 1,
        "loss": {"full": 1, "selective": int(required)},
    }


def test_default_audit_and_counts(monkeypatch, capsys):
    turns = {0: [_turn(3, True), _turn(5, False)], 1: [_turn(4, True)]}
    totals = {
        "full_turns": 2,
        "full_forward_tokens": 8,
        "full_labels": 6,
        "selective_turns": 1,
        "selective_forward_tokens": 3,
        "selective_labels": 2,
    }
    plan = sft.Plan(
        list(sft.update_groups([0])),
        [1],
        turns.__getitem__,
        digest(encode({1: digest(encode(turns[1]))})),
        {"partition": {"train": totals}},
    )
    monkeypatch.setattr(sft, "load_plan", lambda *args: plan)
    sft.train_command(_args("--micro-batch-size", "2"))
    result = json.loads(capsys.readouterr().out)
    assert result["updates_per_arm"] == 2
    assert result["training"]["full"] == {
        "padded_tokens": 20,
        "forward_tokens": 16,
        "labels": 12,
        "turns": 4,
    }
    assert result["training"]["selective"]["padded_tokens"] == 6
    turns[1][0]["input_ids"][0] = 42
    with pytest.raises(ValueError, match="Validation inputs"):
        sft.audit_plan(plan, 1)
    totals["selective_labels"] += 1
    with pytest.raises(ValueError, match="selective labels"):
        sft.audit_plan(plan, 1)
    with pytest.raises(ValueError, match="valid optimizer"):
        sft.train_command(_args("--mode", "tiny", "--arm", "full", "--stop-after", "3"))


def test_pilot_exercises_longest_common_example():
    groups = [{"indices": [i], "epoch": 1, "update": i + 1} for i in range(3)]
    rows = [[_turn(3, True)], [_turn(7, False), _turn(4, True)], [_turn(6, True)]]
    result = sft._pilot_groups(groups, rows.__getitem__)
    assert [g["source_update"] for g in result] == [1, 3]
    assert [g["update"] for g in result] == [1, 2]
    assert groups[2]["update"] == 3
    rows[0] = [_turn(9, True)]
    assert sft._pilot_groups(groups, rows.__getitem__)[1]["source_update"] == 2


def test_frozen_plan_if_exported():
    if not (sft.DEFAULT_OUT / "report.json").exists() or not (sft.TOKENS / "tokens.jsonl").exists():
        pytest.skip("Local frozen export not installed")
    plan = sft.load_plan(sft.DEFAULT_OUT, sft.TOKENS, "plan")
    report = sft.audit_plan(plan, 1)
    assert report["updates_per_arm"] == 238
    assert report["validation_dialogues"] == 100
    assert report["training"]["full"]["labels"] == 1331660
    assert report["training"]["selective"]["labels"] == 1178740
    pilot = sft.load_plan(sft.DEFAULT_OUT, sft.TOKENS, "pilot")
    assert sft.settings(pilot, "pilot", 1)["source_updates"] == [1, 35]
    assert (
        max(len(e["input_ids"]) for g in pilot.groups for e in pilot.examples(g, "selective"))
        == 5015
    )
    tiny = sft.load_plan(sft.DEFAULT_OUT, sft.TOKENS, "tiny")
    assert len(tiny.validation) == 4 and len(tiny.groups) == 2
    assert set(tiny.groups[0]["indices"]) == set(tiny.groups[1]["indices"])
    assert tiny.target_hash == pilot.target_hash != plan.target_hash
