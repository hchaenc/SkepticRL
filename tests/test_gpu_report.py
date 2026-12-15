"""Check the public GPU pilot metrics without downloading weights or importing torch."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from skepticrl.training import gpu_report as audit
from skepticrl.training.freeze import REPORT_SHA256

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def test_public_pilot_counts_and_clipping():
    report = json.loads((DATA / "sft-gpu-pilot.json").read_bytes())
    common = report["common"]
    assert common["protocol_sha256"] == REPORT_SHA256
    assert (common["source_updates"], common["updates"]) == ([1, 35], 2)
    assert common["warmup_steps"] == 12 and common["max_grad_norm"] == 1.0
    expected = {
        "full_mb1": (220, 634856, 634856, 11294, 11294, 2),
        "selective_mb1": (202, 582768, 582768, 10329, 10329, 1),
        "full_mb2": (220, 634856, 673878, 11294, 22588, 2),
    }
    assert set(report["runs"]) == set(expected)
    for name, run in report["runs"].items():
        rows = run["steps"]
        assert [s["source_update"] for s in rows] == common["source_updates"]
        keys = ("turns", "forward_tokens", "padded_tokens", "labels", "projected_positions")
        counts = tuple(sum(s[k] for s in rows) for k in keys)
        assert (*counts, run["clipped_steps"]) == expected[name]
        assert run["clipped_steps"] == sum(s["pre_clip_norm"] > 1 for s in rows)
        assert run["peak_allocated_bytes"] == max(s["peak_allocated_bytes"] for s in rows)
        for field, total in run["training"].items():
            assert sum(s[field] for s in rows) == total
        assert run["forward_tokens_per_second"] == pytest.approx(
            counts[1] / run["training"]["train_seconds"]
        )
        val = run["validation"]
        assert (val["val_tokens_required"], val["val_tokens_optional"], val["val_tokens_all"]) == (
            931,
            102,
            1033,
        )
        assert val["val_loss_all"] == pytest.approx(
            (931 * val["val_loss_required"] + 102 * val["val_loss_optional"]) / 1033
        )


def test_projection_counts_use_union_in_each_microbatch():
    rows = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
    ]
    single, one = audit._counts(rows, 1)
    batched, two = audit._counts(rows, 2)
    assert (one, two) == (4, 6)
    assert single["labels"] == batched["labels"] == 4
    assert single["padded_tokens"] == 7 and batched["padded_tokens"] == 8


def test_audit_rejects_inconsistent_metrics(monkeypatch):
    plan = SimpleNamespace(
        groups=[{"epoch": 1, "update": 1, "source_update": 1}],
        validation=[0],
        target_hash="same",
        read=lambda i: [
            {"input_ids": [1, 2, 3], "prompt_length": 1, "loss": {"selective": 1}},
            {"input_ids": [1, 2], "prompt_length": 1, "loss": {"selective": 0}},
        ],
        examples=lambda group, arm: [{"input_ids": [1, 2], "labels": [-100, 2]}],
    )
    recipe = {"mode": "pilot", "learning_rate": 0.1, "warmup_steps": 1, "max_grad_norm": 1}
    monkeypatch.setattr(audit, "settings", lambda *args: recipe)
    config = {**recipe, "dtype": "bfloat16", "arm": "full", "initial_sha256": "init"}
    val = {
        "epoch": 1,
        "update": 1,
        "val_targets_sha256": "same",
        "validation_seconds": 1,
        "val_tokens_required": 2,
        "val_tokens_optional": 1,
        "val_tokens_all": 3,
        "val_loss_required": 1,
        "val_loss_optional": 4,
        "val_loss_all": 2,
    }
    total = {"turns": 1, "forward_tokens": 2, "padded_tokens": 2, "labels": 1, "train_seconds": 1}
    summary = {
        "arm": "full",
        "mode": "pilot",
        "completed": True,
        "updates": 1,
        "training": total,
        "initial_sha256": "init",
        "peak_allocated_bytes": 5,
        "validation": [val],
    }
    row = {
        **total,
        "epoch": 1,
        "update": 1,
        "weight_sum": 1,
        "grad_norm": 1.05,
        "loss": 0.5,
        "peak_allocated_bytes": 5,
        "lr": 0.1,
    }

    def run():
        return audit._audit_run(
            plan, config, summary, {"updates": [row], "validation": [val]}, "full", 1
        )

    assert run()["clipped_steps"] == 1
    for data, key, wrong in (
        (row, "lr", 0.2),
        (row, "grad_norm", float("nan")),
        (row, "labels", 2),
        (val, "val_loss_all", 1),
        (val, "val_targets_sha256", "different"),
        (summary, "peak_allocated_bytes", 4),
        (summary, "initial_sha256", "other"),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(data, key, wrong)
            with pytest.raises(ValueError):
                run()


def test_rebuild_when_private_inputs_available():
    if not all(p.exists() for p in (audit.METRICS, audit.DEFAULT_OUT, audit.TOKENS)):
        pytest.skip("Local pilot exports not installed")
    assert audit.build_report() == json.loads((DATA / "sft-gpu-pilot.json").read_bytes())
