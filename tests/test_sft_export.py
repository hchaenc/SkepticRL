"""Small end-to-end exports exercise the same disk checks as the 2,000-example CLI."""

import json
import sys
from collections import Counter
from pathlib import Path
from shutil import copytree

import pytest

from skepticrl.benchmark import store
from skepticrl.cli import main
from skepticrl.training import corpus
from skepticrl.training.mix import quotas, slots

ROOT = Path(__file__).resolve().parents[1]
SIZE = 40


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    out = tmp_path_factory.mktemp("mixed") / "sample"
    corpus.export_corpus(out, size=SIZE)
    return out


def _contents(root):
    return {p.name: p.read_bytes() for p in root.iterdir()}


def test_mixed_export_is_private_and_replayable(saved):
    original = _contents(saved)
    assert set(original) == {*corpus.DATA, "report.json", "manifest.json"}
    assert saved.stat().st_mode & 0o077 == 0
    manifest = json.loads(original["manifest.json"])
    assert manifest["replayed"] == SIZE
    assert manifest["loss_unit"] == "message" and manifest["generated_tokens_per_call"] == 0
    for name, checksum in manifest["files"].items():
        assert store.digest(original[name]) == checksum
    assert corpus.export_corpus(saved, size=SIZE, check=True) == manifest
    assert _contents(saved) == original

    rows = list(map(json.loads, original["candidates.jsonl"].splitlines()))
    keep = [r for r in rows if r["selected"]]
    assert [r["stream"] for r in keep] == list(slots(SIZE))
    assert len({r["task_id"] for r in rows}) == len(rows) > SIZE
    assert manifest["next_indices"] == Counter(r["stream"] for r in rows)
    assert all("example_index" not in r for r in rows if not r["selected"])
    examples = original["sft.jsonl"].splitlines(keepends=True)
    assert len(set(examples)) == SIZE
    for i, (line, row) in enumerate(zip(examples, keep, strict=True)):
        assert row["example_index"] == i and row["example_sha256"] == store.digest(line)
        chat = json.loads(line)
        assert set(chat) == {"messages", "loss"}
        assert set(chat["loss"]) == {"full", "selective", "weighted"}
        assert row["task_id"].encode() not in line
        assert row["snapshot_sha256"].encode() not in original["report.json"]


@pytest.mark.parametrize("name", [*corpus.DATA, "report.json", "manifest.json"])
def test_existing_files_never_overwritten(saved, tmp_path, name):
    target = copytree(saved, tmp_path / "private")
    file = target / name
    file.write_bytes(file.read_bytes()[:-8])
    changed = _contents(target)
    with pytest.raises(ValueError):
        corpus.export_corpus(target, size=SIZE)
    assert _contents(target) == changed


def test_recomputed_checksums_do_not_bypass_candidate_regeneration(saved, tmp_path):
    target = copytree(saved, tmp_path / "private")
    path = target / "candidates.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"selected":false', b'"selected":true', 1))
    manifest = target / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["files"][path.name] = store.digest(path.read_bytes())
    manifest.write_bytes(store.encode(data) + b"\n")
    with pytest.raises(ValueError, match="candidates.jsonl"):
        corpus.export_corpus(target, size=SIZE, check=True)


def test_export_replays_the_written_arguments_and_discards_a_failed_stage(tmp_path, monkeypatch):
    target = tmp_path / "new"
    materialize = corpus._materialize

    def corrupt(root, size, *, check):
        materialize(root, size, check=check)
        file = root / "sft.jsonl"
        lines = file.read_bytes().splitlines(keepends=True)
        example = json.loads(lines[0])
        example["messages"][2]["tool_calls"][0]["id"] = "different"
        lines[0] = corpus.json_line(example)
        file.write_bytes(b"".join(lines))
        # Also change the private per-example checksum to isolate the independent replay.
        audit = root / "candidates.jsonl"
        rows = list(map(json.loads, audit.read_bytes().splitlines()))
        first = next(r for r in rows if r["selected"])
        first["example_sha256"] = store.digest(lines[0])
        audit.write_bytes(b"".join(map(corpus.json_line, rows)))

    monkeypatch.setattr(corpus, "_materialize", corrupt)
    with pytest.raises(ValueError, match="Replay failed at sft.jsonl line 1"):
        corpus.export_corpus(target, size=20)
    assert not list(tmp_path.iterdir())


def test_cli_check_does_not_create_or_replace_a_corpus(tmp_path, monkeypatch, capsys):
    target = tmp_path / "missing"
    monkeypatch.setattr(sys, "argv", ["skepticrl", "sft-export", "--out", str(target), "--check"])
    with pytest.raises(SystemExit):
        main()
    assert "No existing corpus" in capsys.readouterr().err
    assert not target.exists()


def test_published_export_matches_rehearsal_and_covers_required_skills():
    data = ROOT / "docs/data"
    report = json.loads((data / "sft-corpus.json").read_text())
    prior = json.loads((data / "sft-mix.json").read_text())
    assert report["selection"] == prior["probe"]
    assert report["rehearsal_sha256"] == corpus.REHEARSAL == store.digest(store.encode(prior))
    assert report["replayed"] == corpus.TARGET == 2000
    assert report["assistant_calls"] == 13311
    streams = report["selection"]["by_stream"]
    assert {k: v["accepted"]["n"] for k, v in streams.items()} == quotas(corpus.TARGET)
    assert all(s["status"] == "covered" for s in report["skills"].values())
    assert all(
        n > 0 for band in report["stale_proofs_by_band_and_pages"].values() for n in band.values()
    )
    assert all(len(bytes.fromhex(d)) == 32 for d in report["data_sha256"].values())
    assert not any(key in json.dumps(report) for key in ('"messages"', '"task_id"', '"seed"'))
