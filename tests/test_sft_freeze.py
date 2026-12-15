"""Protocol integrity checks, with no dependence on private training exports in CI."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from skepticrl.benchmark import store
from skepticrl.training import alignment, freeze, partition


def test_holdout_enforces_quota_and_keeps_shared_starts_in_training():
    rows = [
        {
            "stream": stream,
            "family": "clean" if i < 29 else "recoverable",
            "task_id": f"{stream}-{i}",
            "opening": f"{stream}-{i}",
        }
        for stream in ["one", "two"]
        for i in range(40)
    ]
    first = partition.validation_indices(rows)
    a, b = min(first), max(first)
    rows[a]["opening"] = rows[b]["opening"] = "same public prefix"
    selected = partition.validation_indices(rows)
    assert not selected.intersection([a, b])
    assert Counter((rows[i]["stream"], rows[i]["family"]) for i in selected) == {
        ("one", "clean"): 1,
        ("two", "clean"): 1,
        ("one", "recoverable"): 1,
        ("two", "recoverable"): 1,
    }
    reverse = rows[::-1]
    assert {reverse[i]["task_id"] for i in partition.validation_indices(reverse)} == {
        rows[i]["task_id"] for i in selected
    }
    with pytest.raises(ValueError, match="distinct"):
        partition.validation_indices([{**r, "opening": "same"} for r in rows])


def test_read_index_exposes_turns_only_and_checks_hash(tmp_path):
    data = tmp_path / "tokens.jsonl"
    line = b'{"turns":[{"input_ids":[7]}]}\n'
    data.write_bytes(b"ignored\n" + line)
    split = {"records": [{"task_id": "private", "offset": 8, "token_sha256": store.digest(line)}]}
    assert partition.read_turns(data, split, 0) == [{"input_ids": [7]}]
    with pytest.raises(ValueError, match="index"):
        partition.read_turns(data, split, -1)
    data.write_bytes(b"ignored\n" + line.replace(b"7", b"8"))
    with pytest.raises(ValueError, match="changed"):
        partition.read_turns(data, split, 0)


def test_freeze_rejects_missing_source_and_preserves_existing_files(monkeypatch, tmp_path):
    out = tmp_path / "protocol"
    with pytest.raises(ValueError, match="No existing"):
        freeze.freeze_protocol(out, check=True)
    with pytest.raises(OSError):
        freeze.freeze_protocol(out, source=tmp_path / "missing")
    assert not out.exists()
    files = {"split.json": b"{}", "updates.jsonl": b"{}\n", "e5-ids.json": b"[]"}
    report = {"files": {k: store.digest(v) for k, v in files.items()}}
    files.update({"report.json": store.encode(report), "manifest.json": b"{}"})
    monkeypatch.setattr(freeze, "_build", lambda source, tokens: files)
    with pytest.raises(ValueError, match="pinned"):
        freeze.freeze_protocol(out)
    assert not out.exists()
    monkeypatch.setattr(freeze, "REPORT_SHA256", store.digest(files["report.json"]))
    assert freeze.freeze_protocol(out) == freeze.freeze_protocol(out, check=True) == report
    assert freeze.load_protocol(out) == ({}, [{}], report)
    (out / "updates.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        freeze.freeze_protocol(out)
    with pytest.raises(ValueError, match="fingerprint"):
        freeze.load_protocol(out)
    assert (out / "updates.jsonl").read_text() == "changed"


def test_public_freeze_matches_input_fingerprints():
    data = Path("docs/data/sft-protocol.json").read_bytes()
    assert sha256(data).hexdigest() == freeze.REPORT_SHA256
    report = json.loads(data)
    assert report["token_manifest_sha256"] == partition.TOKENS_SHA256
    assert all(
        key not in data for key in (b'"task_id"', b'"input_ids"', b'"indices"', b'"messages"')
    )
    public = json.loads(Path("docs/data/sft-tokens.json").read_bytes())
    audit = report["partition"]
    assert [audit[k]["dialogues"] for k in ("train", "validation")] == [1900, 100]
    for arm in ("full", "selective"):
        for key, target in (("labels", "labeled_tokens"), ("turns", "supervised_turns")):
            assert (
                sum(audit[k][f"{arm}_{key}"] for k in ("train", "validation"))
                == public["arms"][arm][target]
            )
    assert report["max_sequence_length"] >= public["sequence_tokens"]["max"]
    assert report["alignment"]["updates"] == 238
    assert alignment.protocol_spec().items() <= report["alignment"].items()
    assert report["partition"]["validation"]["skills"]["stale_sources"] == 3


def test_optional_full_protocol_rebuild(tmp_path):
    if not all((root / "manifest.json").is_file() for root in (freeze.CORPUS, freeze.TOKENS)):
        pytest.skip("Private mixed corpus and token export required")
    dest = tmp_path / "protocol"
    result = freeze.freeze_protocol(dest)
    split, groups, report = freeze.load_protocol(dest)
    assert report == result
    assert set(split["train"]).isdisjoint(split["validation"])
    assert sorted(split["train"] + split["validation"]) == list(range(2000))
    assert len(groups) == 238 and groups[-1]["update"] == 238
    assert {i for g in groups for i in g["indices"]} == set(split["train"])
    assert (dest / "report.json").read_bytes() == Path("docs/data/sft-protocol.json").read_bytes()
