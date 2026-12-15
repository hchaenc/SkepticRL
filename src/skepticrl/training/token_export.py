"""Offline, deterministic export of the frozen mixed Train corpus for causal SFT."""

import json
from math import ceil, fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents.batch import RunConfig
from ..agents.protocol import ENABLE_THINKING, MAX_TOKENS
from ..agents.study import REVISION
from ..benchmark import store
from ..scenario import Settings
from .corpus import DEFAULT_OUT as CORPUS
from .corpus import _digests, _record, _save_or_check
from .dialogue import json_line
from .qwen_tokens import (
    ARMS,
    CONTEXT,
    EOS,
    EPISODE,
    LIBRARIES,
    TOKENIZER_DIR,
    TOKENIZER_FILES,
    load_tokenizer,
    tokenize_dialogue,
    training_example,
)

DEFAULT_OUT = Path("artifacts/training/v1/qwen3-4b-tokens")
# Exact Week 3B.2 replayed source. A rewritten local manifest cannot authorize new rows.
SOURCE_SHA256 = "25b689259b2868bc86076c707f90504e7e98a043851fa2b8fe3be0c943e9291c"
OUTPUTS = ("messages.jsonl", "tokens.jsonl")


def _source(root: Path) -> dict:
    raw = (root / "manifest.json").read_bytes()
    if store.digest(raw) != SOURCE_SHA256:
        raise ValueError("Expected the frozen Week 3B.2 source manifest")
    manifest = json.loads(raw)
    if _digests(root, manifest["files"]) != manifest["files"]:
        raise ValueError("Source checksum mismatch. Run skepticrl sft-export --check")
    return manifest


def _stats(values):
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p50": ordered[ceil(len(values) * 0.5) - 1],
        "p95": ordered[ceil(len(values) * 0.95) - 1],
        "max": ordered[-1],
        "total": sum(ordered),
    }


def _render(root, source, tokenizer, check):
    tools = json.loads((source / "tools.json").read_bytes())
    prefixes, completions, episodes, requested, sequences = [], [], [], [], []
    optional_calls = optional_tokens = 0
    supervised = {arm: [] for arm in ARMS}
    mode = "rb" if check else "xb"
    with (
        (source / "sft.jsonl").open("rb") as rows,
        (root / OUTPUTS[0]).open(mode) as chats,
        (root / OUTPUTS[1]).open(mode) as data,
    ):
        for line, raw in enumerate(rows, 1):
            try:
                chat, turns = tokenize_dialogue(json.loads(raw), tools, tokenizer)
            except ValueError as exc:
                raise ValueError(f"sft.jsonl line {line}: {exc}") from exc
            _record(chats, json_line(chat), check)
            _record(data, json_line({"turns": turns}), check)
            spent = 0
            for idx, turn in enumerate(turns):
                prefix = turn["prompt_length"]
                length = len(turn["input_ids"])
                generated = length - prefix
                prefixes.append(prefix)
                completions.append(generated)
                sequences.append(length)
                requested.append(prefix + min(MAX_TOKENS, EPISODE - spent))
                spent += generated
                # Exercise the same span expansion the trainer will use, including
                # zero-loss turns. Validate the boundary against the source weights.
                for arm in ARMS:
                    example = training_example(turn, arm)
                    w = chat["loss"][arm][2 * idx + 2]
                    start = prefix if w else length
                    if (
                        example["labels"] != [-100] * start + turn["input_ids"][start:]
                        or example["loss_weights"] != [0] * prefix + [w] * generated
                    ):
                        raise ValueError(f"Invalid {arm} token labels at line {line}")
                    if w:
                        supervised[arm].append((generated, w))
                if not turn["loss"]["selective"]:
                    optional_calls += 1
                    optional_tokens += generated
            episodes.append(spent)
        if check and (chats.read(1) or data.read(1)):
            raise ValueError("Unexpected extra token export rows")

    arms = {}
    for arm, records in supervised.items():
        labeled = sum(n for n, _ in records)
        arms[arm] = {
            "supervised_turns": len(records),
            "labeled_tokens": labeled,
            "token_weight_sum": (
                round(fsum(n * w for n, w in records), 6) if arm == "weighted" else labeled
            ),
        }
    return {
        "dialogues": len(episodes),
        "assistant_calls": len(completions),
        "updated_tool_replies": len(completions) - len(episodes),
        "optional_calls": optional_calls,
        "optional_tokens": optional_tokens,
        "prompt_tokens_per_call": _stats(prefixes),
        "generated_tokens_per_call": _stats(completions),
        "generated_tokens_per_episode": _stats(episodes),
        "sequence_tokens": _stats(sequences),
        "max_prompt_plus_allowance": max(requested),
        "arms": arms,
    }


def _process(root: Path, source: Path, assets: Path, check: bool):
    source_manifest = _source(source)
    if check:
        existing = json.loads((root / "manifest.json").read_bytes())
        if not isinstance(existing, dict) or existing.get("files") != _digests(
            root, (*OUTPUTS, "report.json")
        ):
            raise ValueError("Token export checksum mismatch")
    tokenizer = load_tokenizer(assets)
    summary = _render(root, source, tokenizer, check)
    if summary["dialogues"] != source_manifest["replayed"] or (
        summary["assistant_calls"] != source_manifest["assistant_calls"]
    ):
        raise ValueError("Token export did not preserve all source calls")
    report = {
        "schema": "sft-tokens-v1",
        "source_manifest_sha256": SOURCE_SHA256,
        "model": RunConfig.model,
        "revision": REVISION,
        "enable_thinking": ENABLE_THINKING,
        "tokenizer_sha256": TOKENIZER_FILES,
        "libraries": LIBRARIES,
        "eos_token_id": EOS,
        "limits": {
            "turn": MAX_TOKENS,
            "episode": EPISODE,
            "calls": Settings.max_tool_calls,
            "context": CONTEXT,
        },
        **summary,
        "data_sha256": _digests(root, OUTPUTS),
    }
    blob = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    _save_or_check(root / "report.json", blob, check)
    manifest = {
        "schema": report["schema"],
        "source_manifest_sha256": SOURCE_SHA256,
        "files": {**report["data_sha256"], "report.json": store.digest(blob)},
    }
    _save_or_check(root / "manifest.json", store.encode(manifest) + b"\n", check)
    return report


def export_tokens(out=DEFAULT_OUT, *, source=CORPUS, assets=TOKENIZER_DIR, check=False):
    """Create once in a private staging directory. Verify existing files without writes."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError("Use a private token export directory")
    if check or out.exists():
        if not (out / "manifest.json").is_file():
            raise ValueError("No existing token export manifest to check")
        return _process(out, source, assets, True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "private"
        stage.mkdir(mode=0o700)
        report = _process(stage, source, assets, False)
        if out.exists() or out.is_symlink():
            raise ValueError("Output directory appeared during tokenization")
        stage.rename(out)
    return report


def add_tokenize_command(commands):
    p = commands.add_parser("sft-tokenize", help="Render and check Qwen3-4B SFT targets offline")
    p.add_argument("--source", type=Path, default=CORPUS, help="Frozen sft-export directory")
    p.add_argument(
        "--tokenizer-dir", type=Path, default=TOKENIZER_DIR, help="Pinned tokenizer files"
    )
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Private output directory")
    p.add_argument("--check", action="store_true", help="Verify an existing export without writes")


def tokenize_command(args):
    report = export_tokens(
        args.out, source=args.source, assets=args.tokenizer_dir, check=args.check
    )
    print(f"Verified {report['dialogues']} dialogues and {report['assistant_calls']} targets")
    print(f"Audit report: {args.out / 'report.json'}")
