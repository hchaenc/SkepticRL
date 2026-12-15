"""Reconcile the Week 3C.2 GPU metrics with the frozen pilot on CPU."""

import argparse
import json
import math
import re
from pathlib import Path

from ..benchmark.store import digest, encode
from .sft import DEFAULT_OUT, TOKENS, batches, load_plan, settings

METRICS = Path("artifacts/week3c2-metrics")
RUNS = (("lora", "full", 1), ("lora", "selective", 1), ("lora-mb2", "full", 2))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _positive(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"Invalid {name}")
    return value


def _counts(rows, size):
    """Reproduce dynamic padding and the batch-wide prediction indices in token_losses."""
    turns = forward = padded = labels = projected = 0
    for batch in batches(rows, size):
        turns += len(batch)
        lengths = [len(row["input_ids"]) for row in batch]
        forward += sum(lengths)
        padded += max(lengths) * len(batch)
        positions = set()
        for row in batch:
            target = {i for i, y in enumerate(row["labels"][1:]) if y != -100}
            labels += len(target)
            positions.update(target)
        projected += len(positions) * len(batch)
    counts = {"turns": turns, "forward_tokens": forward, "padded_tokens": padded, "labels": labels}
    return counts, projected


def _validation(plan, entry):
    totals = {"required": 0, "optional": 0}
    for i in plan.validation:
        for turn in plan.read(i):
            key = "required" if turn["loss"]["selective"] else "optional"
            totals[key] += len(turn["input_ids"]) - turn["prompt_length"]
    totals["all"] = sum(totals.values())
    _require(entry["val_targets_sha256"] == plan.target_hash, "Validation fingerprint mismatch")
    _require((entry["epoch"], entry["update"]) == (1, len(plan.groups)), "Wrong validation step")
    result = {"validation_seconds": _positive(entry["validation_seconds"], "validation time")}
    for key, count in totals.items():
        _require(entry[f"val_tokens_{key}"] == count, "Wrong held-out token count")
        result[f"val_tokens_{key}"] = count
        result[f"val_loss_{key}"] = _positive(entry[f"val_loss_{key}"], "validation loss")
    combined = sum(totals[k] * result[f"val_loss_{k}"] for k in ("required", "optional"))
    _require(
        math.isclose(combined / totals["all"], result["val_loss_all"]), "Validation mean mismatch"
    )
    return result


def _audit_run(plan, config, summary, progress, arm, size):
    recipe = settings(plan, "pilot", size)
    expected = {**recipe, "dtype": "bfloat16", "arm": arm}
    _require(all(config.get(k) == v for k, v in expected.items()), "Pilot recipe mismatch")
    _require(
        summary["completed"] is True and summary["updates"] == len(plan.groups), "Incomplete pilot"
    )
    for field in ("mode", "arm", "initial_sha256"):
        _require(summary[field] == config[field], f"Summary mismatch for {field}")
    _require(summary["validation"] == progress["validation"], "Validation records disagree")
    (entry,) = progress["validation"]
    validation = _validation(plan, entry)
    steps = []
    for group, row in zip(plan.groups, progress["updates"], strict=True):
        counts, projected = _counts(plan.examples(group, arm), size)
        expected_row = {
            **counts,
            "weight_sum": counts["labels"],
            "epoch": group["epoch"],
            "update": group["update"],
        }
        _require(all(row[k] == v for k, v in expected_row.items()), "Update or token counts differ")
        lr = recipe["learning_rate"] * group["update"] / recipe["warmup_steps"]
        _require(math.isclose(lr, row["lr"]), "Wrong warmup rate")
        steps.append(
            {
                **counts,
                "source_update": group["source_update"],
                "projected_positions": projected,
                "lr": lr,
                "loss": _positive(row["loss"], "loss"),
                "pre_clip_norm": _positive(row["grad_norm"], "gradient norm"),
                "train_seconds": _positive(row["train_seconds"], "training time"),
                "peak_allocated_bytes": _positive(row["peak_allocated_bytes"], "allocated bytes"),
            }
        )
    total = {
        k: sum(s[k] for s in steps)
        for k in ("turns", "forward_tokens", "padded_tokens", "labels", "train_seconds")
    }
    peak = max(s["peak_allocated_bytes"] for s in steps)
    _require(
        total == summary["training"] and peak == summary["peak_allocated_bytes"],
        "Training summary mismatch",
    )
    return {
        "arm": arm,
        "micro_batch_size": size,
        "steps": steps,
        "training": total,
        "peak_allocated_bytes": peak,
        "clipped_steps": sum(s["pre_clip_norm"] > recipe["max_grad_norm"] for s in steps),
        "forward_tokens_per_second": total["forward_tokens"] / total["train_seconds"],
        "validation": validation,
    }


def build_report(root=METRICS):
    plan = load_plan(DEFAULT_OUT, TOKENS, "pilot")
    runs = {}
    shared = None
    for folder, arm, size in RUNS:
        path = root / folder / "pilot" / arm
        config = json.loads((path / "config.json").read_bytes())
        summary = json.loads((path / "summary.json").read_bytes())
        progress = json.loads((path / "step-000002/progress.json").read_bytes())
        runtime = {k: config[k] for k in ("initial_sha256", "trainable_parameters", "dtype")}
        _require(
            re.fullmatch("[0-9a-f]{64}", runtime["initial_sha256"]), "Invalid initialization hash"
        )
        packages = ("torch", "transformers", "peft", "accelerate", "safetensors")
        runtime["versions"] = {name: config["versions"][name] for name in packages}
        _require(
            all(re.fullmatch(r"[0-9]+(?:[.][0-9]+)+", v) for v in runtime["versions"].values()),
            "Invalid package version",
        )
        _require(runtime["trainable_parameters"] == 33_030_144, "Unexpected adapter size")
        if shared is None:
            shared = runtime
        _require(runtime == shared, "Initialization or runtime differs across runs")
        run = _audit_run(plan, config, summary, progress, arm, size)
        run["source_sha256"] = digest(encode([config, summary, progress]))
        runs[f"{arm}_mb{size}"] = run
    common = settings(plan, "pilot", 1)
    del common["micro_batch_size"]
    return {"schema": "sft-gpu-pilot-v1", "common": {**common, **shared}, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=METRICS)
    parser.add_argument("--check", type=Path, help="Compare against a published JSON report")
    args = parser.parse_args()
    report = build_report(args.metrics)
    if args.check:
        _require(report == json.loads(args.check.read_bytes()), "Published report differs")
        print("Verified three GPU pilots against the frozen inputs and published report.")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
