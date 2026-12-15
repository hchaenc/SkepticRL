"""Frozen dialogue plans for offline checks, small rehearsals and single-GPU SFT."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path

from ..benchmark.store import digest, encode
from .alignment import EPOCHS, SEED, update_examples, update_groups
from .corpus import _digests
from .freeze import DEFAULT_OUT, REPORT_SHA256, TOKENS, load_protocol
from .partition import MAX_LENGTH, TOKENS_SHA256, read_turns
from .qwen_tokens import ARMS

ROOT = Path("artifacts/training/v1/lora")
MODES = ("plan", "tiny", "pilot", "train")


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


@dataclass
class Plan:
    groups: list[dict]
    validation: list[int]
    read: Callable[[int], list[dict]]
    target_hash: str
    report: dict

    def examples(self, group, arm):
        return update_examples(group["indices"], self.read, arm)


def _pilot_groups(groups, read):
    """Exercise the longest common training example without disturbing the formal order."""

    def longest_required(group):
        return max(
            len(turn["input_ids"])
            for index in group["indices"]
            for turn in read(index)
            if turn["loss"]["selective"]
        )

    longest = max((g for g in groups if g["epoch"] == 1), key=longest_required)
    second = groups[1] if longest == groups[0] else longest
    return [
        {**g, "source_update": g["update"], "update": i}
        for i, g in enumerate((groups[0], second), 1)
    ]


def load_plan(protocol: Path, tokens: Path, mode: str) -> Plan:
    split, groups, report = load_protocol(protocol)
    manifest = (tokens / "manifest.json").read_bytes()
    if digest(manifest) != TOKENS_SHA256 or (
        _digests(tokens, ["tokens.jsonl"])["tokens.jsonl"]
        != json.loads(manifest)["files"]["tokens.jsonl"]
    ):
        raise ValueError("Training tokens do not match Week 3B.3")
    if groups != list(update_groups(split["train"])) or set(split["train"]).intersection(
        split["validation"]
    ):
        raise ValueError("Unexpected training schedule or validation overlap")
    read = partial(read_turns, tokens / "tokens.jsonl", split)
    validation = split["validation"]
    target_hash = report["alignment"]["val_targets_sha256"]
    if mode in ("tiny", "pilot"):
        # Disjoint output namespaces. Rehearsals can never be resumed as formal training.
        validation = validation[:4]
        target_hash = digest(encode({i: digest(encode(read(i))) for i in validation}))
        if mode == "tiny":
            groups = list(update_groups(groups[0]["indices"][:2]))
        else:
            groups = _pilot_groups(groups, read)
    return Plan(groups, validation, read, target_hash, report)


def audit_plan(plan: Plan, micro_batch: int) -> dict:
    """Walk the real rows for both arms without importing torch or touching model weights."""
    training = plan.report["partition"]["train"]
    summary = {}
    for arm in ("full", "selective"):
        total = Counter()
        for group in plan.groups:
            count = 0
            for batch in batches(plan.examples(group, arm), micro_batch):
                length = max(len(e["input_ids"]) for e in batch)
                if length > MAX_LENGTH:
                    raise ValueError("Sequence exceeds frozen limit")
                count += len(batch)
                total["padded_tokens"] += length * len(batch)
                total["forward_tokens"] += sum(len(e["input_ids"]) for e in batch)
                total["labels"] += sum(sum(e["loss_weights"]) for e in batch)
            if not count:
                raise ValueError("Empty update")
            total["turns"] += count
        for key in ("turns", "forward_tokens", "labels"):
            if total[key] != EPOCHS * training[f"{arm}_{key}"]:
                raise ValueError(f"Unexpected {arm} {key} count")
        summary[arm] = dict(total)
    hashes = {i: digest(encode(plan.read(i))) for i in plan.validation}
    if digest(encode(hashes)) != plan.target_hash:
        raise ValueError("Validation inputs changed")
    return {
        "protocol_sha256": REPORT_SHA256,
        "updates_per_arm": len(plan.groups),
        "validation_dialogues": len(hashes),
        "micro_batch_size": micro_batch,
        "training": summary,
    }


def settings(plan: Plan, mode: str, micro_batch: int) -> dict:
    """Record a common, arm-independent recipe before taking the first optimizer step."""
    return {
        "schema": "sft-lora-v1",
        **(
            {"source_updates": [g["source_update"] for g in plan.groups]} if mode == "pilot" else {}
        ),
        "mode": mode,
        "protocol_sha256": REPORT_SHA256,
        "schedule_sha256": digest(encode(plan.groups)),
        "val_targets_sha256": plan.target_hash,
        "model": "random-tiny-qwen3" if mode == "tiny" else plan.report["model"],
        "revision": None if mode == "tiny" else plan.report["revision"],
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "micro_batch_size": micro_batch,
        "updates": len(plan.groups),
        "schedule_steps": plan.report["alignment"]["updates"],
        "warmup_steps": 12,
        "learning_rate": 1e-4,
        "min_lr_ratio": 0.1,
        "max_grad_norm": 1.0,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "lora": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.0,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
    }


def add_train_command(commands):
    p = commands.add_parser("sft-train", help="Audit aligned updates or run Qwen3 LoRA SFT")
    p.add_argument("--mode", choices=MODES, default="plan", help="Default plan only checks data")
    p.add_argument("--arm", choices=ARMS, help="Required for tiny, pilot and train")
    p.add_argument("--micro-batch-size", type=int, default=1, help="Calls per forward pass")
    p.add_argument("--protocol", type=Path, default=DEFAULT_OUT)
    p.add_argument("--tokens", type=Path, default=TOKENS)
    p.add_argument("--out", type=Path, default=ROOT, help="Root for separate mode and arm runs")
    p.add_argument(
        "--resume", action="store_true", help="Continue from the latest verified checkpoint"
    )
    p.add_argument(
        "--stop-after", type=int, help="Save and pause at this absolute optimizer update"
    )


def train_command(args):
    if args.micro_batch_size < 1:
        raise ValueError("Use a positive micro-batch size")
    if args.mode == "plan":
        if args.arm or args.resume or args.stop_after is not None:
            raise ValueError("Plan checks both arms. Use a training mode for run options")
    elif not args.arm:
        raise ValueError("Choose an explicit --arm for a training run")
    plan = load_plan(args.protocol, args.tokens, args.mode)
    if args.mode == "plan":
        result = audit_plan(plan, args.micro_batch_size)
    else:
        if args.stop_after is not None and not 1 <= args.stop_after <= len(plan.groups):
            raise ValueError("--stop-after must be a valid optimizer update")
        try:
            from .trainer import run_training
        except ImportError as exc:
            raise ValueError(
                "Install the optional stack with uv sync --locked --inexact --extra train"
            ) from exc
        result = run_training(
            plan,
            settings(plan, args.mode, args.micro_batch_size),
            args.arm,
            args.out,
            resume=args.resume,
            stop_after=args.stop_after,
        )
    print(json.dumps(result, indent=2, allow_nan=False))
