"""Exercise both single-GPU launch plans without a GPU, network or model download."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from skepticrl.agents.study import REFERENCE_MODEL as REFERENCE
from skepticrl.agents.study import REFERENCE_REVISION as PIN

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "serve_qwen.sh"


def _plan(**settings):
    return subprocess.run(
        ["bash", str(LAUNCHER), "--dry-run"],
        env={"PATH": os.environ["PATH"], **settings},
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("settings", "model", "revision", "sequences", "memory"),
    [
        ({}, "Qwen/Qwen3-4B", "main", "4", "0.85"),
        ({"MODEL_REVISION": "a" * 40}, "Qwen/Qwen3-4B", "a" * 40, "4", "0.85"),
        ({"MODEL_ID": REFERENCE}, REFERENCE, PIN, "2", "0.90"),
        ({"MODEL_ID": REFERENCE, "MODEL_REVISION": PIN}, REFERENCE, PIN, "2", "0.90"),
    ],
)
def test_launch_plan(settings, model, revision, sequences, memory):
    result = _plan(**settings)
    result.check_returncode()
    args = shlex.split(result.stdout)
    assert args[:5] == ["vllm", "serve", model, "--revision", revision]
    assert "--enable-auto-tool-choice" in args
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": "8000",
        "--dtype": "bfloat16",
        "--max-model-len": "16384",
        "--max-num-seqs": sequences,
        "--gpu-memory-utilization": memory,
        "--tool-call-parser": "hermes",
        "--generation-config": "vllm",
    }.items():
        assert args[args.index(flag) + 1] == value


def test_invalid_target_never_produces_a_command():
    assert _plan(MODEL_ID="unknown").returncode
    for wrong in ("main", "0" * 40):
        result = _plan(MODEL_ID=REFERENCE, MODEL_REVISION=wrong)
        assert result.returncode and "pinned" in result.stderr and not result.stdout
