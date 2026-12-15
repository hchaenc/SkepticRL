"""A conversation-level holdout and random access to the frozen Qwen turn records."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..benchmark import store
from .alignment import SEED
from .corpus import _digests
from .mix import TARGET, mix_case, quotas
from .token_export import SOURCE_SHA256, _source

TOKENS_SHA256 = "9e8a958cf735fbb4e8c8bc89274f96717c5e9250df5284df0a3aba2bc11dfe4b"
MAX_LENGTH = 5120
DENOMINATOR = 20  # Exactly 5% per stream.


def validation_indices(rows: list[dict]) -> set[int]:
    """Largest remainder within each stream, with unique opening prompts in validation."""
    counts = Counter(r["opening"] for r in rows)
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        strata[row["stream"]][row["family"]].append(i)

    selected = set()
    for families in strata.values():
        size = sum(map(len, families.values()))
        if size % DENOMINATOR:
            raise ValueError("Expected whole holdout quotas per stream")
        seats = {k: len(g) // DENOMINATOR for k, g in families.items()}
        order = sorted(families, key=lambda k: (-(len(families[k]) % DENOMINATOR), k))
        for family in order[: size // DENOMINATOR - sum(seats.values())]:
            seats[family] += 1
        for family, indices in families.items():
            pool = [i for i in indices if counts[rows[i]["opening"]] == 1]
            pool.sort(key=lambda i: store.digest(f"{SEED}:{rows[i]['task_id']}".encode()))
            n = seats[family]
            if len(pool) < n:
                raise ValueError("Too few distinct opening prompts in a validation stratum")
            selected.update(pool[:n])
    return selected


def _read_rows(source: Path, tokens: Path) -> list[dict]:
    _source(source)
    raw = (tokens / "manifest.json").read_bytes()
    if store.digest(raw) != TOKENS_SHA256:
        raise ValueError("Expected the frozen Week 3B.3 token manifest")
    manifest = json.loads(raw)
    if manifest["source_manifest_sha256"] != SOURCE_SHA256 or (
        _digests(tokens, manifest["files"]) != manifest["files"]
    ):
        raise ValueError("Token input checksum mismatch")
    with (source / "candidates.jsonl").open("rb") as candidates:
        rows = [r for r in map(json.loads, candidates) if r["selected"]]
    if Counter(r["stream"] for r in rows) != quotas(TARGET):
        raise ValueError("Unexpected mixed corpus quotas")
    cases = []
    offset = 0
    with (tokens / "tokens.jsonl").open("rb") as data:
        for i, (row, line) in enumerate(zip(rows, data, strict=True)):
            case = mix_case(row["stream"], row["index"])
            if row["example_index"] != i or row["task_id"] != case.task_id:
                raise ValueError("Dialogue indices disagree with accepted candidates")
            cases.append(case)
            turns = json.loads(line)["turns"]
            first = turns[0]
            prefix = first["input_ids"][: first["prompt_length"]]
            row["opening"] = store.digest(store.encode(prefix))
            row["offset"] = offset
            row["token_sha256"] = store.digest(line)
            offset += len(line)
            row["counts"] = Counter()
            for turn in turns:
                length = len(turn["input_ids"])
                if length > MAX_LENGTH:
                    raise ValueError("Training would truncate an input")
                for arm in ("full", "selective"):
                    if turn["loss"][arm]:
                        row["counts"][f"{arm}_turns"] += 1
                        row["counts"][f"{arm}_labels"] += length - turn["prompt_length"]
                        row["counts"][f"{arm}_forward_tokens"] += length
    store.check_isolation({"mixed_sft": cases})
    if len({r["snapshot_sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated environment snapshot")
    return rows


def _summary(rows):
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])
    return {
        "dialogues": len(rows),
        "streams": dict(Counter(r["stream"] for r in rows)),
        "families": dict(Counter(r["family"] for r in rows)),
        "skills": dict(Counter(k for r in rows for k in r["skills"])),
        "optional_labels": counts["full_labels"] - counts["selective_labels"],
        **counts,
    }


def partition(source: Path, tokens: Path):
    rows = _read_rows(source, tokens)
    valid = validation_indices(rows)
    train = [i for i in range(len(rows)) if i not in valid]
    training = [rows[i] for i in train]
    held = [rows[i] for i in sorted(valid)]
    for key in ("task_id", "snapshot_sha256", "token_sha256", "opening"):
        if {r[key] for r in training}.intersection(r[key] for r in held):
            raise ValueError(f"Train/validation overlap in {key}")
    split = {
        "train": train,
        "validation": sorted(valid),
        "records": [{k: r[k] for k in ("task_id", "offset", "token_sha256")} for r in rows],
    }
    report = {
        "validation_fraction": 1 / DENOMINATOR,
        "seed": SEED,
        "strata": ["stream", "family"],
        "duplicate_opening_groups_train_only": sum(
            n > 1 for n in Counter(r["opening"] for r in rows).values()
        ),
        "train": _summary(training),
        "validation": _summary(held),
    }
    # Both validation passes must score every action even for the selective model.
    validation = report["validation"]
    del validation["selective_forward_tokens"]
    validation["evaluated_turns_per_arm"] = validation["full_turns"]
    validation["evaluated_tokens_per_arm"] = validation["full_labels"]
    return split, report


def read_turns(path: Path, split: dict, index: int) -> list[dict]:
    """Return only a verified token row. Keep private IDs and split metadata out of inputs."""
    records = split["records"]
    if type(index) is not int or not 0 <= index < len(records):
        raise ValueError("Invalid dialogue index")
    record = records[index]
    with path.open("rb") as f:
        f.seek(record["offset"])
        raw = f.readline()
    if store.digest(raw) != record["token_sha256"]:
        raise ValueError("Dialogue token record changed")
    return json.loads(raw)["turns"]
