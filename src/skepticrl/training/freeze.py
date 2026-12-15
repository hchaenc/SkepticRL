"""Freeze aligned SFT training and the independent E5 evaluation design on CPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents.e5 import freeze_e5
from ..agents.e5_check import check_equivalence
from ..agents.study import REVISION
from ..benchmark import store
from .alignment import EPOCHS, protocol_spec, update_groups
from .corpus import _digests
from .partition import MAX_LENGTH, TOKENS_SHA256, partition, read_turns
from .token_export import CORPUS, SOURCE_SHA256
from .token_export import DEFAULT_OUT as TOKENS

DEFAULT_OUT = Path("artifacts/training/v1/sft-protocol")
# SHA-256 of docs/data/sft-protocol.json, including all three private artifact digests.
REPORT_SHA256 = "16ee9ccaa2213c6215926ab95280b9a4c59bb1324a5188411fda672ec67c2980"


def _build(source: Path, tokens: Path) -> dict[str, bytes]:
    split, audit = partition(source, tokens)
    updates = list(update_groups(split["train"]))
    for epoch in range(1, EPOCHS + 1):
        indices = [i for g in updates if g["epoch"] == epoch for i in g["indices"]]
        if sorted(indices) != split["train"]:
            raise ValueError("Training schedule omitted, duplicated or leaked a dialogue")
    targets = {
        i: store.digest(store.encode(read_turns(tokens / "tokens.jsonl", split, i)))
        for i in split["validation"]
    }
    ids, e5 = freeze_e5()
    if set(ids).intersection(r["task_id"] for r in split["records"]):
        raise ValueError("E5 and SFT tasks overlap")
    files = {
        "split.json": store.encode(split) + b"\n",
        "updates.jsonl": b"".join(store.encode(g) + b"\n" for g in updates),
        "e5-ids.json": store.encode(ids) + b"\n",
    }
    report = {
        "schema": "sft-protocol-v1",
        "corpus_manifest_sha256": SOURCE_SHA256,
        "token_manifest_sha256": TOKENS_SHA256,
        "model": "Qwen/Qwen3-4B",
        "revision": REVISION,
        "max_sequence_length": MAX_LENGTH,
        "partition": audit,
        "alignment": {
            **protocol_spec(),
            "arms": ["full", "selective"],
            "reserve": "weighted",
            "shared": [
                "initial_adapter_weights",
                "optimizer",
                "learning_rate_schedule",
                "data_order",
            ],
            "updates": len(updates),
            "updates_per_epoch": len(updates) // EPOCHS,
            "final_group_size": len(updates[-1]["indices"]),
            "primary_comparison_update": len(updates),
            "val_targets_sha256": store.digest(store.encode(targets)),
        },
        "e5": e5,
        "equivalence": check_equivalence(),
        "files": {name: store.digest(data) for name, data in files.items()},
    }
    files["report.json"] = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    manifest = {"schema": report["schema"], "files": {k: store.digest(v) for k, v in files.items()}}
    files["manifest.json"] = store.encode(manifest) + b"\n"
    return files


def freeze_protocol(out=DEFAULT_OUT, *, source=CORPUS, tokens=TOKENS, check=False):
    """Build once. Reconstruct every byte when checking an existing freeze."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError("Use a private protocol directory")
    existing = check or out.exists()
    if existing and not (out / "manifest.json").is_file():
        raise ValueError("No existing protocol manifest to check")
    files = _build(source, tokens)
    if store.digest(files["report.json"]) != REPORT_SHA256:
        raise ValueError("Generated protocol differs from the pinned Week 3B.4 design")
    if existing:
        if _digests(out, files) != {k: store.digest(v) for k, v in files.items()}:
            raise ValueError("Frozen protocol mismatch. Existing files left untouched")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "private"
            stage.mkdir(mode=0o700)
            for name, data in files.items():
                (stage / name).write_bytes(data)
            if out.exists() or out.is_symlink():
                raise ValueError("Output directory appeared during protocol freeze")
            stage.rename(out)
    return json.loads(files["report.json"])


def load_protocol(out=DEFAULT_OUT) -> tuple[dict, list[dict], dict]:
    """Read the frozen schedule for 3C without rerunning the E5 fixtures."""
    raw = (out / "report.json").read_bytes()
    if store.digest(raw) != REPORT_SHA256:
        raise ValueError("Protocol report fingerprint mismatch")
    report = json.loads(raw)
    if _digests(out, report["files"]) != report["files"]:
        raise ValueError("Protocol artifact fingerprint mismatch")
    split = json.loads((out / "split.json").read_bytes())
    updates = [json.loads(line) for line in (out / "updates.jsonl").read_bytes().splitlines()]
    return split, updates, report


def add_freeze_command(commands):
    parser = commands.add_parser(
        "sft-freeze", help="Freeze the SFT comparison and E5 design offline"
    )
    parser.add_argument("--source", type=Path, default=CORPUS, help="Replayed mixed SFT export")
    parser.add_argument("--tokens", type=Path, default=TOKENS, help="Qwen3-4B token export")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Private protocol directory")
    parser.add_argument(
        "--check", action="store_true", help="Verify an existing freeze without writes"
    )


def freeze_command(args):
    report = freeze_protocol(args.out, source=args.source, tokens=args.tokens, check=args.check)
    for split in ("train", "validation"):
        data = report["partition"][split]
        print(f"{split}: {data['dialogues']} dialogues, {data['full_turns']} targets")
    print(f"Updates per arm: {report['alignment']['updates']}")
    print(f"E5 scripted fixtures verified: {report['equivalence']['fixtures']}")
    print(f"Protocol: {args.out / 'report.json'}")
