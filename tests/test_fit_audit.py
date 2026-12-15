"""Synthetic paired checkpoints with no private data, optimizer, or ML stack."""

import json
import math

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import eval_adapters, fit_audit, sft


def _turns(i):
    return [
        {"input_ids": [0] * (i + 2), "prompt_length": 1, "loss": {"full": 1, "selective": 1}},
        {"input_ids": [0, 1], "prompt_length": 1, "loss": {"full": 1, "selective": 0}},
    ]


def _save(path, config, updates, validation):
    step = path / f"step-{len(updates):06d}"
    (step / "adapter").mkdir(parents=True)
    payload = {
        "adapter/adapter_model.safetensors": f"{path.name}-{len(updates)}".encode(),
        "adapter/adapter_config.json": b"{}",
        "progress.json": encode({"updates": updates, "validation": validation}),
    }
    for name, data in payload.items():
        (step / name).write_bytes(data)
    files = {k: digest(data) for k, data in payload.items()}
    (step / "manifest.json").write_bytes(
        encode({"run_sha256": digest(encode(config)), "files": files})
    )


@pytest.fixture
def pair(tmp_path, monkeypatch):
    groups = [{"epoch": j // 2 + 1, "update": j + 1, "indices": [j % 2]} for j in range(4)]
    valid = {
        "dialogues": 1,
        "full_turns": 3,
        "selective_turns": 2,
        "full_labels": 5,
        "selective_labels": 3,
    }
    report = {
        "model": "student",
        "revision": "pinned",
        "alignment": {"updates": 4, "updates_per_epoch": 2},
        "partition": {"validation": valid},
    }
    plan = sft.Plan(groups, [2], _turns, "b" * 64, report)
    for module in (fit_audit, eval_adapters):
        monkeypatch.setattr(module, "load_plan", lambda *_: plan)
    for arm in ("full", "selective"):
        path = tmp_path / arm
        config = dict(
            sft.settings(plan, "train", 1), arm=arm, dtype="bfloat16", initial_sha256="a" * 64
        )
        validation, updates = [], []
        turns = 2 if arm == "full" else 1
        for j in range(4):
            labels = turns + j % 2
            updates.append(
                {
                    "epoch": j // 2 + 1,
                    "update": j + 1,
                    "turns": turns,
                    "labels": labels,
                    "forward_tokens": labels + turns,
                    "padded_tokens": labels + turns,
                    "weight_sum": float(labels),
                    "loss": (j % 2 + 1) / 4,
                    "grad_norm": 1.1 if j == 0 else 0.1,
                    "lr": 0.0001,
                    "train_seconds": 1,
                    "peak_allocated_bytes": 100 + j,
                }
            )
            if j % 2:
                loss = 0.4 if j == 1 else 0.01
                validation.append(
                    {
                        "epoch": j // 2 + 1,
                        "update": j + 1,
                        "val_targets_sha256": plan.target_hash,
                        "val_tokens_all": 5,
                        "val_tokens_required": 3,
                        "val_tokens_optional": 2,
                        "val_loss_all": (loss * 3 + 2) / 5,
                        "val_loss_required": loss,
                        "val_loss_optional": 1.0,
                        "validation_seconds": 2,
                    }
                )
                _save(path, config, updates, validation)
        totals = {
            k: sum(r[k] for r in updates)
            for k in ("turns", "forward_tokens", "padded_tokens", "labels", "train_seconds")
        }
        summary = {
            "mode": "train",
            "completed": True,
            "updates": 4,
            "latest": "step-000004/adapter",
            "initial_sha256": config["initial_sha256"],
            "arm": arm,
            "primary_update": 4,
            "candidate_update": 4,
            "validation": validation,
            "training": totals,
            "peak_allocated_bytes": 103,
        }
        (path / "config.json").write_bytes(encode(config))
        (path / "summary.json").write_bytes(encode(summary))
    return tmp_path


def test_offline_aggregate_and_token_weighting(pair):
    report = fit_audit.fit_audit(pair)
    assert report["validation"]["calls"] == {"all": 3, "required": 2, "optional": 1}
    assert report["validation"]["tokens"] == {"all": 5, "required": 3, "optional": 2}
    first, last = report["arms"]["full"]["epochs"]
    assert first["train_loss"] == pytest.approx((2 * 0.25 + 3 * 0.5) / 5)
    assert report["arms"]["selective"]["epochs"][0]["train_loss"] == pytest.approx(1.25 / 3)
    assert first["clipped_steps"] == 1 and last["clipped_steps"] == 0
    assert first["required_token_errors_upper_bound"] == 1
    assert first["required_exact_calls_lower_bound"] == 1
    assert first["required_geometric_mean_probability"] == pytest.approx(math.exp(-0.4))
    assert last["required_token_errors_upper_bound"] == 0
    assert last["required_exact_calls_lower_bound"] == 2
    assert last["optional_nll_share"] == pytest.approx(2 / 2.03)
    raw = json.dumps(report, allow_nan=False)
    assert str(pair) not in raw and "input_ids" not in raw and "a" * 64 not in raw


@pytest.mark.parametrize("step", [2, 4])
@pytest.mark.parametrize(
    "name", ["adapter/adapter_model.safetensors", "adapter/adapter_config.json", "progress.json"]
)
def test_damaged_checkpoint(pair, step, name):
    (pair / "selective" / f"step-{step:06d}" / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        fit_audit.fit_audit(pair)


@pytest.mark.parametrize(
    "case", ["prefix", "loss", "norm", "counts", "summary", "choice", "mean", "coverage"]
)
def test_inconsistent_log_even_with_matching_digest(pair, case):
    root = pair / "full"
    step = root / ("step-000002" if case == "prefix" else "step-000004")
    summary = json.loads((root / "summary.json").read_bytes())
    log = json.loads((step / "progress.json").read_bytes())
    last = log["updates"][-1]
    if case == "prefix":
        last["loss"] = 1.2
    elif case == "loss":
        last["loss"] = float("nan")
    elif case == "norm":
        last["grad_norm"] = -1
    elif case == "counts":
        last["labels"] += 1
    elif case == "summary":
        summary["training"]["turns"] += 1
    elif case == "choice":
        summary["candidate_update"] = 2
    else:
        field = "val_loss_all" if case == "mean" else "val_tokens_all"
        log["validation"][-1][field] += 1
        summary["validation"] = log["validation"]
    (root / "summary.json").write_bytes(encode(summary))
    raw = json.dumps(log).encode()
    (step / "progress.json").write_bytes(raw)
    manifest = json.loads((step / "manifest.json").read_bytes())
    manifest["files"]["progress.json"] = digest(raw)
    (step / "manifest.json").write_bytes(encode(manifest))
    with pytest.raises(ValueError):
        fit_audit.fit_audit(pair)


@pytest.mark.parametrize("loss,upper,lower", [(0.0, 0, 2), (math.log(2), 1, 1), (10.0, 3, 0)])
def test_required_nll_bound_is_conservative_and_clamped(loss, upper, lower):
    held = {"tokens": {"all": 4, "required": 3, "optional": 1}, "calls": {"required": 2}}
    entry = {
        "val_tokens_all": 4,
        "val_tokens_required": 3,
        "val_tokens_optional": 1,
        "val_loss_all": loss / 4,
        "val_loss_required": loss / 3,
        "val_loss_optional": 0.0,
        "validation_seconds": 1.0,
    }
    row = fit_audit._validation(entry, held)
    assert row["required_token_errors_upper_bound"] == upper
    assert row["required_exact_calls_lower_bound"] == lower
    assert row["optional_nll_share"] == (0.0 if loss else None)
