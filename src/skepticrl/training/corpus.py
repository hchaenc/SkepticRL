"""Build a private, replay-checked mixed SFT corpus. Publish aggregates only."""

import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents.protocol import ENABLE_THINKING, PROTOCOL
from ..agents.schemas import tools_for
from ..benchmark import store
from .corpus_audit import corpus_audit
from .dialogue import json_line
from .mix import TARGET, mix_case, quotas, screened_mix, slots
from .mix_report import mix_report, summarize_mix
from .replay import replay_example

DEFAULT_OUT = Path("artifacts/training/v1/sft-mix-2000")
# Canonical hash of docs/data/sft-mix.json (the Week 3B.1 rehearsal).
REHEARSAL = "0b1f96d56bc6b2dda8679db8e89ee747685bddce44b6ba958d49b6aee70ae8dc"
DATA = ("sft.jsonl", "candidates.jsonl", "tools.json")


def _save_or_check(path: Path, expected: bytes, check: bool):
    if check:
        if path.read_bytes() != expected:
            raise ValueError(f"Corpus mismatch in {path.name}")
    else:
        with path.open("xb") as f:
            f.write(expected)


def _record(f, data: bytes, check: bool):
    if check:
        if f.readline() != data:
            raise ValueError(f"Corpus mismatch in {Path(f.name).name}")
    else:
        f.write(data)


def _materialize(root: Path, size: int, *, check: bool):
    """Stream all attempts, including rejects. Only selected chats enter sft.jsonl."""
    _save_or_check(root / "tools.json", json_line(tools_for("clarified")), check)
    mode = "rb" if check else "xb"
    with (root / "sft.jsonl").open(mode) as chats, (root / "candidates.jsonl").open(mode) as audit:
        count = 0
        for row, demo in screened_mix(size):
            if row["selected"]:
                raw = json_line(demo.example(include_weighted=True))
                _record(chats, raw, check)
                row.update(example_index=count, example_sha256=store.digest(raw))
                count += 1
            _record(audit, json_line(row), check)
        if count != size or (check and (chats.read(1) or audit.read(1))):
            raise ValueError("Unexpected corpus length")


def _audit_disk(root: Path, size: int) -> dict:
    """Link each retained chat to one attempt and replay the actual JSONL bytes."""
    rows = [json.loads(line) for line in (root / "candidates.jsonl").read_bytes().splitlines()]
    offsets = Counter()
    plan = []
    expected = iter(slots(size))
    stream = next(expected)
    for row in rows:
        if row["stream"] != stream or row["index"] != offsets[stream]:
            raise ValueError("Candidate order or stream-local index mismatch")
        case = mix_case(stream, offsets[stream])
        if case.task_id != row["task_id"] or case.options["seed"] < 3_000_000:
            raise ValueError("Invalid mixed Train provenance")
        plan.append(case)
        offsets[stream] += 1
        if row["selected"]:
            stream = next(expected, None)
    store.check_isolation({"mixed_sft": plan})

    calls = 0

    def records():
        nonlocal calls
        index = 0
        with (root / "sft.jsonl").open("rb") as chats:
            for row in rows:
                if not row["selected"]:
                    if "example_index" in row or "example_sha256" in row:
                        raise ValueError("Rejected candidate linked to a training dialogue")
                    yield row, None
                    continue
                line = chats.readline()
                if row["example_index"] != index or row["example_sha256"] != store.digest(line):
                    raise ValueError(f"Bad dialogue link at sft.jsonl line {index + 1}")
                example = json.loads(line)
                try:
                    calls += replay_example(example, row)
                except ValueError as exc:
                    raise ValueError(f"Replay failed at sft.jsonl line {index + 1}: {exc}") from exc
                index += 1
                yield row, example
            if index != size or chats.read(1):
                raise ValueError("Unexpected number of training dialogues")

    summary = summarize_mix(size, records())
    if calls != summary["message_weight_sums"]["all"]["full"]:
        raise ValueError("Assistant turn count mismatch")
    rehearsal = {**mix_report(size), "probe": summary}
    digest = store.digest(store.encode(rehearsal))
    audit = corpus_audit(rows)
    if size == TARGET:
        if digest != REHEARSAL:
            raise ValueError("Export differs from the pinned Week 3B.1 rehearsal")
        if any(v["status"] != "covered" for v in audit["skills"].values()):
            raise ValueError("Missing required skill")
        if any(not all(band.values()) for band in audit["stale_proofs_by_band_and_pages"].values()):
            raise ValueError("Missing dual-timestamp proof in a risk/page cell")
    return {
        "schema": "sft-corpus-v1",
        "protocol": PROTOCOL,
        "guidance": "pagination",
        "tool_version": "clarified",
        "enable_thinking": ENABLE_THINKING,
        "loss_unit": "message",
        "generated_tokens_per_call": 0,
        "replayed": size,
        "assistant_calls": calls,
        "rehearsal_sha256": digest,
        "consumed_plan_sha256": store.digest(store.encode(plan)),
        "next_indices": dict(offsets),
        "selection": summary,
        **audit,
    }


def _digests(root: Path, names) -> dict[str, str]:
    result = {}
    for name in names:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or invalid corpus file: {name}")
        with path.open("rb") as f:
            result[name] = file_digest(f, "sha256").hexdigest()
    return result


def _process(root: Path, size: int, *, check: bool) -> dict:
    if check:
        manifest = json.loads((root / "manifest.json").read_bytes())
        if not isinstance(manifest, dict) or manifest.get("replayed") != size:
            raise ValueError("Existing corpus has a different target or invalid manifest")
        if manifest.get("files") != _digests(root, (*DATA, "report.json")):
            raise ValueError("Corpus checksum mismatch. Existing files left untouched.")
    _materialize(root, size, check=check)
    report = _audit_disk(root, size)
    report["data_sha256"] = _digests(root, DATA)
    blob = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    _save_or_check(root / "report.json", blob, check)
    manifest = {
        key: report[key]
        for key in (
            "schema",
            "protocol",
            "guidance",
            "tool_version",
            "enable_thinking",
            "loss_unit",
            "generated_tokens_per_call",
            "replayed",
            "assistant_calls",
            "rehearsal_sha256",
            "consumed_plan_sha256",
            "next_indices",
        )
    }
    manifest["files"] = {**report["data_sha256"], "report.json": store.digest(blob)}
    _save_or_check(root / "manifest.json", store.encode(manifest) + b"\n", check)
    return manifest


def export_corpus(out: Path, *, size: int = TARGET, check: bool = False) -> dict:
    """Verify before publication. An existing directory can only be checked."""
    quotas(size)
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError("Use a private corpus directory")
    if check or out.exists():
        if not (out / "manifest.json").is_file():
            raise ValueError("No existing corpus manifest to check")
        return _process(out, size, check=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "private"
        stage.mkdir(mode=0o700)
        manifest = _process(stage, size, check=False)
        if out.exists() or out.is_symlink():
            raise ValueError("Output directory appeared during export")
        stage.rename(out)
    return manifest


def add_export_command(commands):
    p = commands.add_parser("sft-export", help="Export and replay the mixed Train corpus on CPU")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Private output directory")
    p.add_argument("--check", action="store_true", help="Check an existing export without writes")


def export_command(args):
    manifest = export_corpus(args.out, check=args.check)
    print(f"Verified {manifest['replayed']} examples and {manifest['assistant_calls']} calls")
    print(f"Audit report: {args.out / 'report.json'}")
