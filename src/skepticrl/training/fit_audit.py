"""Offline audit of paired SFT training and teacher-forced validation fit."""

import math
from collections import Counter
from pathlib import Path

from ..benchmark.store import encode
from .alignment import select_checkpoint
from .corpus import _digests
from .eval_adapters import _FILES, _read, final_adapters
from .sft import DEFAULT_OUT, TOKENS, load_plan, settings

_COUNTS = ("turns", "labels", "forward_tokens", "padded_tokens")


def _progress(directory, adapter, first_step):
    """The first epoch must be the exact prefix of the validated final run."""
    last = directory / f"step-{adapter['update']:06d}"
    final = _read(last / "progress.json")
    first = directory / f"step-{first_step:06d}"
    if first.is_symlink() or (first / "adapter").is_symlink():
        raise ValueError("Expected independent first-epoch checkpoint")
    manifest = _read(first / "manifest.json")
    files = manifest.get("files")
    hashes = _digests(first, _FILES)
    if (
        manifest.get("run_sha256") != adapter["training_config_sha256"]
        or not isinstance(files, dict)
        or not files.get("progress.json")
        or any(files.get(k) != v or not (first / k).stat().st_size for k, v in hashes.items())
        or hashes["adapter/adapter_config.json"] != adapter["adapter_config_sha256"]
    ):
        raise ValueError("First-epoch adapter or training configuration mismatch")
    early = _read(first / "progress.json", sha256=files["progress.json"])
    expected = {"updates": final["updates"][:first_step], "validation": final["validation"][:1]}
    if encode(early) != encode(expected):
        raise ValueError("First-epoch progress disagrees with final checkpoint")
    return final


def _training_counts(plan):
    """Read each token row once. Keep counts only, even across multiple epochs."""
    counts = {}
    for group in plan.groups:
        for i in group["indices"]:
            if i in counts:
                continue
            counts[i] = {"full": Counter(), "selective": Counter()}
            for turn in plan.read(i):
                size = len(turn["input_ids"])
                for arm, values in counts[i].items():
                    if turn["loss"][arm]:
                        values.update(
                            turns=1, labels=size - turn["prompt_length"], forward_tokens=size
                        )
    return counts


def _check_updates(plan, arm, counts, rows, summary):
    for group, row in zip(plan.groups, rows, strict=True):
        expected = Counter()
        for i in group["indices"]:
            expected.update(counts[i][arm])
        expected["padded_tokens"] = expected["forward_tokens"]  # frozen microbatch size one
        if any(type(row.get(k)) is not int or row[k] != expected[k] for k in _COUNTS) or (
            row.get("weight_sum") != expected["labels"]
        ):
            raise ValueError("Training update differs from frozen token counts")
        for key in ("loss", "grad_norm", "train_seconds", "lr"):
            value = row.get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid training {key}")
        if (
            not row["train_seconds"]
            or not row["lr"]
            or (
                type(row.get("peak_allocated_bytes")) is not int or row["peak_allocated_bytes"] <= 0
            )
        ):
            raise ValueError("Invalid training time, learning rate or memory")
    total = summary.get("training")
    if (
        not isinstance(total, dict)
        or any(total.get(k) != sum(r[k] for r in rows) for k in _COUNTS)
        or type(total.get("train_seconds")) not in (int, float)
        or not math.isclose(total["train_seconds"], math.fsum(r["train_seconds"] for r in rows))
        or summary.get("peak_allocated_bytes") != max(r["peak_allocated_bytes"] for r in rows)
    ):
        raise ValueError("Training summary mismatch")


def _validation(entry, held):
    # select_checkpoint already validates nonnegative finite NLLs and shared targets.
    tokens = held["tokens"]
    if any(entry[f"val_tokens_{k}"] != n for k, n in tokens.items()):
        raise ValueError("Validation counts differ from frozen holdout")
    seconds = entry.get("validation_seconds")
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid validation time")
    totals = {k: n * entry[f"val_loss_{k}"] for k, n in tokens.items()}
    required, optional = totals["required"], totals["optional"]
    if not math.isfinite(totals["all"]) or not math.isclose(totals["all"], required + optional):
        raise ValueError("Validation mean mismatch")
    # An incorrect argmax implies p(target) <= 1/2. Each affected call contains
    # at least one such token. The bounds concern fixed histories, not rollouts.
    upper = min(tokens["required"], math.floor(required / math.log(2)))
    return {
        **{f"val_loss_{k}": entry[f"val_loss_{k}"] for k in tokens},
        "validation_seconds": seconds,
        "required_nll_sum": required,
        "required_geometric_mean_probability": math.exp(-entry["val_loss_required"]),
        "optional_nll_share": optional / (required + optional) if required + optional else None,
        "required_token_errors_upper_bound": upper,
        "required_exact_calls_lower_bound": max(0, held["calls"]["required"] - upper),
    }


def _epoch(rows, entry, held, clip):
    mass = sum(r["weight_sum"] for r in rows)
    return {
        "epoch": entry["epoch"],
        "update": entry["update"],
        **{k: sum(r[k] for r in rows) for k in _COUNTS},
        "train_loss": math.fsum(r["weight_sum"] * r["loss"] for r in rows) / mass,
        "train_seconds": math.fsum(r["train_seconds"] for r in rows),
        "clipped_steps": sum(r["grad_norm"] > clip for r in rows),
        "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows),
        **_validation(entry, held),
    }


def fit_audit(train: Path) -> dict:
    """Check both checkpoint pairs and return only aggregates, without loading PyTorch."""
    adapters = final_adapters(train)
    plan = load_plan(DEFAULT_OUT, TOKENS, "train")
    recipe = settings(plan, "train", 1)
    alignment = plan.report["alignment"]
    valid = plan.report["partition"]["validation"]
    held = {"dialogues": valid["dialogues"]}
    for output, field in (("calls", "turns"), ("tokens", "labels")):
        total = valid[f"full_{field}"]
        required = valid[f"selective_{field}"]
        held[output] = {"all": total, "required": required, "optional": total - required}

    counts = _training_counts(plan)
    arms = {}
    for arm, adapter in adapters.items():
        directory = train / arm
        summary = _read(directory / "summary.json")
        log = _progress(directory, adapter, alignment["updates_per_epoch"])
        rows = log["updates"]
        _check_updates(plan, arm, counts, rows, summary)
        candidate = select_checkpoint(log["validation"], expected_targets=plan.target_hash)
        chosen = log["validation"][candidate - 1]["update"]
        if chosen != summary.get("candidate_update"):
            raise ValueError("Wrong validation-selected checkpoint")
        epochs = []
        for entry in log["validation"]:
            subset = [r for r in rows if r["epoch"] == entry["epoch"]]
            epochs.append(_epoch(subset, entry, held, recipe["max_grad_norm"]))
        arms[arm] = {
            "candidate_update": chosen,
            "primary_update": adapter["update"],
            "epochs": epochs,
        }
    return {
        "schema": "sft-fit-v1",
        "protocol_sha256": recipe["protocol_sha256"],
        "validation": held,
        "arms": arms,
    }
