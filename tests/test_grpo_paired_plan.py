"""Design lock only. Explicitly keep the previous eight-attempt runs replayable."""

import json
import os
import subprocess
import sys
from pathlib import Path

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import grpo_paired_plan as design
from skepticrl.training import grpo_pilot as pilot
from skepticrl.training import grpo_protocol
from skepticrl.training.sampling import plan_cases

ROOT = Path(__file__).resolve().parents[1]


def test_plan_matches_public_freeze_and_uses_fresh_tasks():
    out = subprocess.run(
        [sys.executable, "-B", "scripts/run_grpo.py", "--mode", "paired-plan"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"},
        check=True,
        text=True,
        capture_output=True,
    )
    spec = json.loads(out.stdout)
    assert (
        spec == design.plan() == json.loads((ROOT / "docs/data/grpo-paired-plan.json").read_bytes())
    )
    old = pilot.plan("short", arm="b")
    assert spec["start_index"] == old["next_unused_index"] == 110
    assert spec["next_unused_index"] == 158
    assert spec["cases_sha256"] == digest(encode(plan_cases("rl", 48, offset=110)))
    assert spec["initial_full_tensors"] == pilot.FULL_TENSORS
    assert spec["monitor"] == old["monitor"]
    assert spec["max_attempts"] == 384
    assert spec["risk_counts"] == [
        {"low": 6, "mid": 7, "high": 3},
        {"low": 8, "mid": 3, "high": 5},
        {"low": 10, "mid": 5, "high": 1},
    ]


def test_no_mutation_of_original_protocol_or_dev_targets():
    spec = design.plan()
    assert spec["sampling"]["group_size"] == 4
    assert spec["attempts_per_task"] == grpo_protocol.ROLLOUTS == 8
    assert spec["branch_token_divisor"] == 4 * 4096
    assert spec["branch_weights"] == ["1-p", "p"]
    assert spec["advance"]["gap_order_strict"] == ["before", "step_2", "step_3"]
    assert spec["schedule"] == "constant" and spec["warmup_steps"] == 0
    assert spec["learning_rate"] == 2e-6 and pilot.LR == 5e-6
    assert pilot.plan("short", arm="a")["sampling"]["group_size"] == 8


def test_runtime_is_an_extension_of_the_preregistered_design():
    import pytest

    runtime = pilot.plan("paired")
    assert all(runtime[key] == value for key, value in design.plan().items())
    assert runtime["windows"] == [16, 16, 16]
    assert runtime["indices"] == list(range(110, 158))
    assert runtime["rollouts"] == 384
    assert runtime["control_indices"] == []
    for bad in ({"arm": "a"}, {"legacy": True}):
        with pytest.raises(ValueError):
            pilot.plan("paired", **bad)


def test_paired_requires_separate_smoke_and_no_arm():
    for args in (
        ["paired", "--out", "missing"],
        ["paired", "--arm", "a"],
        ["paired-cpu", "--out", "missing"],
        ["paired-plan", "--smoke", "missing"],
        ["paired-audit", "--out", "missing"],
        ["paired-audit", "--smoke", "missing"],
        ["paired-audit", "--runs", "a", "b", "--smoke", "missing"],
    ):
        result = subprocess.run(
            [sys.executable, "-B", "scripts/run_grpo.py", "--mode", *args],
            check=False,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": "src"},
            text=True,
            capture_output=True,
        )
        assert result.returncode == 2 and "error:" in result.stderr
