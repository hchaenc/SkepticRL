"""Offline checks using optional local assets or the isolated TRL environment."""

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from skepticrl.training.qwen_tokens import TOKENIZER_DIR

ROOT = Path(__file__).resolve().parents[1]


def _check(script):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / script)],
        cwd=ROOT,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
        timeout=150,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_serial_and_dynamic_batches_match_qwen_token_for_token():
    if not find_spec("transformers") or not (ROOT / TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("Requires pinned local Qwen tokenizer")
    data = _check("check_grpo_rollouts.py")
    a, b = data["groups"]
    assert data["backend"] == "scripted"
    assert a["tokens_sha256"] == "5c9892447c01738b9929d1a6a1c2beeb52bba174575a797dc81105d8c7408216"
    assert b["tokens_sha256"] == "bc20babc60b94b80e95f2a560e87b749fc12e6ad3fcf27d1beaf52e6812dff45"
    assert (a["successes"], a["source"], a["rescue"]) == (4, "mixed_success_failure", True)
    assert (b["successes"], b["source"], b["rescue"]) == (8, "cost_only", False)
    summary = data["advantage_by_source"]
    assert summary["mixed_success_failure"]["mean_abs_advantage"] == pytest.approx(0.75)
    assert summary["cost_only"]["mean_abs_advantage"] == pytest.approx(0.025)
    for group in (a, b):
        assert group["receipts"] == group["direct_submissions"] == 4
        assert group["live_batch_sizes"][0] == 8 and group["live_batch_sizes"][-1] == 4


def test_trl_two_updates_and_frozen_reference():
    pytest.importorskip("trl", minversion="1.20.0")
    result = _check("check_grpo_step.py")
    assert result["adapter_reload"]
    assert all(d > 0 for d in result["adapter_max_abs_changes"])
    first, second = result["steps"]
    assert first["max_reference_shift"] == 0 < second["max_reference_shift"]
    assert [first["groups"], second["groups"]] == [8, 2]
    assert second["active_groups"] == 1
    assert second["advantage_by_source"]["constant"]["groups"] == 1
    assert sum(r["rollouts"] for r in result["advantage_by_source"].values()) == 80
    for step in (first, second):
        assert step["gradient_relative_error"] < 1e-4
        assert step["turns"] == 16 * step["groups"]
        assert step["rollouts"] == 8 * step["groups"]
        assert step["max_logprob_drift"] < 1e-5
