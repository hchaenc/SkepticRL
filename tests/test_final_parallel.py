"""Offline four-worker replay. All tasks, including the HF simulation, come from tiny Dev."""

import gzip
import json
import shutil
from types import SimpleNamespace

import pytest

from skepticrl.agents import final_study as study
from skepticrl.agents import risk_pairs
from skepticrl.benchmark import store
from skepticrl.benchmark.store import digest, encode
from skepticrl.models import hf_behavior
from skepticrl.models.base import BackendError
from skepticrl.models.mock import MockBackend
from skepticrl.training.decision_plan import ORIGINAL_TEST

RUN = "a" * 64
ARMS = ORIGINAL_TEST[:-1]


def _fail(*args, **kwargs):
    pytest.fail("Unexpected model or benchmark access")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    generate = store.cases

    def tiny_dev(split, *, small=False):
        assert (split, small) == ("dev", True)
        return generate(split, small=small)

    monkeypatch.setattr(store, "cases", tiny_dev)
    monkeypatch.setattr(store, "load_split", _fail)
    monkeypatch.setattr(study.final_hf, "Session", _fail)
    monkeypatch.setattr(study.decision_gpu, "reference", _fail)
    monkeypatch.setattr(study, "load_tokenizer", lambda _: object())
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([0] * 120, 100))


def _slot(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture
def archive(tmp_path):
    out = tmp_path / "workers"
    for rank in (2, 0, 3, 1):
        study.run("mock", out, shard=rank, run_id=RUN)
    assert not (out / "complete.json").exists()
    assert not list(out.rglob("report.*"))
    return out


def test_exact_coverage_and_serial_statistics(archive, tmp_path, monkeypatch):
    serial = tmp_path / "serial"
    expected = study.run("mock", serial)
    owners, slots = {}, set()
    for rank in range(4):
        worker = archive / f"shard-{rank}"
        assert (worker / "complete.json").is_file() and (worker / "runtime.json").is_file()
        experiment = json.loads((worker / "experiment.json").read_bytes())
        assert experiment["cohort"] == expected["cohort"]
        part = experiment["partition"]
        assert (part["index"], part["run_id"]) == (rank, RUN)
        files = {p.name for p in (worker / "base").glob("*.json.gz")}
        assert files and slots.isdisjoint(files)
        slots.update(files)
        assert sorted(files) == [f"{i:04d}.json.gz" for i in part["slots"]]
        assert len(files) == part["slots_per_model"]
        assert len(files) == part["episodes"] + 3 * part["risk_histories"]
        for arm in ARMS:
            assert {p.name for p in (worker / arm).glob("*.json.gz")} == files
            for name in files:
                binding = _slot(worker / arm / name)["binding"]
                assert binding[1:] == _slot(serial / arm / name)["binding"][1:]
                # Each deployment episode owns every risk level, across all arms.
                assert owners.setdefault(binding[2], rank) == rank

    assert slots == {f"{i:04d}.json.gz" for i in range(40)}
    groups = {}
    for case in store.cases("dev", small=True):
        if case.track == "paired":
            rank = owners[case.task_id]
            assert groups.setdefault(case.group_id, rank) == rank

    monkeypatch.setattr(study, "MockBackend", _fail)
    merged = study.merge(archive, profile="mock", run_id=RUN)
    expected.pop("complete_sha256")
    assert {key: merged[key] for key in expected} == expected
    receipt = (archive / "complete.json").read_bytes()
    assert digest(receipt) == merged["complete_sha256"]
    assert json.loads(receipt)["shard_seals"] == [
        digest((archive / f"shard-{i}/complete.json").read_bytes()) for i in range(4)
    ]
    assert (archive / "report.json").read_bytes() == encode(merged)
    report = archive / "report.md"
    assert b"MOCK" in report.read_bytes()
    report.unlink()
    assert study.merge(archive, profile="mock", run_id=RUN) == merged
    assert report.is_file()

    # A root seal cannot bypass fresh regrading, even with a recomputed slot hash.
    path = min((archive / "shard-0/base").glob("*.json.gz"))
    saved = _slot(path)
    saved["data"]["row"]["reward"] = 123
    saved.pop("sha256")
    saved["sha256"] = digest(encode(saved))
    path.write_bytes(gzip.compress(encode(saved)))
    with pytest.raises(ValueError):
        study.merge(archive, profile="mock", run_id=RUN)


def test_reject_mixed_missing_duplicate_and_unsealed_workers(archive, tmp_path, monkeypatch):
    other = tmp_path / "other"
    study.run("mock", other, shard=0, run_id="b" * 64)
    monkeypatch.setattr(study, "MockBackend", _fail)

    def reject(profile="mock", run_id=RUN):
        with pytest.raises(ValueError):
            study.merge(archive, profile=profile, run_id=run_id)
        assert not (archive / "complete.json").exists()
        assert not list(archive.glob("report.*"))

    reject(profile="smoke")
    reject(run_id="b" * 64)
    worker = archive / "shard-0"
    worker.rename(tmp_path / "original")
    reject()
    (other / "shard-0").rename(worker)
    reject()
    worker.rename(other / "shard-0")
    shutil.copytree(archive / "shard-1", worker)
    reject()
    worker.rename(tmp_path / "duplicate")
    (tmp_path / "original").rename(worker)
    for path in (worker / "complete.json", next((worker / "base").glob("*.json.gz"))):
        path.rename(tmp_path / "missing")
        reject()
        (tmp_path / "missing").rename(path)
    seal = worker / "complete.json"
    seal.write_bytes(encode({**json.loads(seal.read_bytes()), "runtime_sha256": "0" * 64}))
    reject()


def test_rank_and_resume_only_missing_slots(tmp_path, monkeypatch):
    for rank, run_id in [(-1, RUN), (4, RUN), (True, RUN), (None, RUN), (0, None), (0, "bad")]:
        with pytest.raises(ValueError):
            study.run("mock", tmp_path, shard=rank, run_id=run_id)

    original = study.compact._dev_row
    calls = 0

    def interrupt(case, backend, tokenizer, previous, **kwargs):
        nonlocal calls
        if previous is None:
            calls += 1
            if calls == 2:
                raise BackendError("interrupted")
        return original(case, backend, tokenizer, previous, **kwargs)

    monkeypatch.setattr(study.compact, "_dev_row", interrupt)
    with pytest.raises(BackendError):
        study.run("mock", tmp_path, shard=1, run_id=RUN)
    worker = tmp_path / "shard-1"
    assert len(list((worker / "base").glob("*.json.gz"))) == 1
    assert not (worker / "complete.json").exists()
    with pytest.raises(ValueError):
        study.run("mock", tmp_path, shard=1, run_id="b" * 64)
    study.run("mock", tmp_path, shard=1, run_id=RUN)
    part = json.loads((worker / "experiment.json").read_bytes())["partition"]
    assert calls == len(ARMS) * part["episodes"] + 1
    assert (worker / "complete.json").is_file()
    with pytest.raises(ValueError):
        study.run("mock", tmp_path, shard=1, run_id=RUN)


def test_four_hf_gpus_and_duplicate_uuid(monkeypatch, tmp_path):
    # Exercise the formal path with only the same synthetic Dev records and fake raw IDs.
    spec = study.final_plan.plan()
    manifest, rows = study._cases("smoke", tmp_path, spec)
    fixture = {**manifest, "split": "test"}
    monkeypatch.setattr(study.final_plan, "plan", lambda: {**spec, "dataset": fixture})
    monkeypatch.setattr(store, "load_split", lambda root, split: (fixture, rows))
    scores = {"base": [-4.0], "full": [-0.5], "selective": [-6.0]}
    ref = {"runtime": {}, "probes": [{"name": "one", "positions": [1], "scores": scores}]}
    monkeypatch.setattr(study.grpo_preflight, "_SCORE_SHA256", digest(encode(ref)))
    recorded = []

    class Backend(MockBackend):
        def generate(self, *args, **kwargs):
            reply = super().generate(*args, **kwargs)
            recorded.append(reply)
            self.last_raw = {"token_ids": [len(recorded) - 1], "text": "fixture"}
            return reply

    monkeypatch.setattr(hf_behavior, "prompt_ids", lambda *args: [1, 2])
    monkeypatch.setattr(
        hf_behavior, "_decode", lambda tok, ids, *args: (recorded[ids[0]], "fixture")
    )
    out = tmp_path / "workers"
    with monkeypatch.context() as patch:
        patch.setattr(study.decision_gpu, "reference", lambda bundle: (ref, None))
        patch.setattr(study, "_measure", lambda model, ref: {"one": scores["full"]})
        session = SimpleNamespace(
            model=object(),
            tokenizer=object(),
            shards=hf_behavior.SHARDS,
            backend=lambda arm: Backend("standard"),
        )
        patch.setattr(study.final_hf, "Session", lambda *args: session)

        def collect(folder, rank, gpu):
            session.runtime = {
                **hf_behavior.STACK,
                "gpu": "NVIDIA GeForce RTX 5090",
                "uuid": f"GPU-00000000-0000-0000-0000-{gpu:012d}",
            }
            study.run("collect", folder, shard=rank, run_id=RUN, bundle=tmp_path, paired=tmp_path)

        for i in range(4):
            collect(out, rank=i, gpu=i)
        collect(tmp_path / "duplicate", rank=1, gpu=0)

    # Use an independently sealed shard on GPU 0 so every local check still passes.
    (out / "shard-1").rename(tmp_path / "original")
    (tmp_path / "duplicate/shard-1").rename(out / "shard-1")
    with pytest.raises(ValueError):
        study.merge(out, profile="collect", run_id=RUN)
    assert not (out / "complete.json").exists() and not list(out.rglob("report.*"))
    (out / "shard-1").rename(tmp_path / "duplicate/shard-1")
    (tmp_path / "original").rename(out / "shard-1")
    result = study.merge(out, profile="collect", run_id=RUN)
    assert (result["backend"], result["profile"]) == ("hf", "test")
    assert b"GPU-" not in encode(result) + (out / "report.md").read_bytes()


def test_full_size_placeholder_layout_by_track():
    from collections import Counter

    from skepticrl.agents import final_parallel

    # Deliberately interleave siblings. No task generator, environments or release data.
    records = [
        {"task_id": f"p-{i}", "track": "paired", "group_id": str(i % 300)} for i in range(900)
    ]
    records.extend({"task_id": f"o-{i}", "track": "observable"} for i in range(300))
    records.extend({"task_id": f"d-{i}", "track": "deployment"} for i in range(1000))
    for size in (1, 1000):
        eligible = records[-size:]
        parts = final_parallel.layout(records, eligible)
        slots = []
        for i, part in enumerate(parts):
            assigned = [records[k] for k in part.episodes]
            assert Counter(r["track"] for r in assigned) == {
                "paired": 225,
                "observable": 75,
                "deployment": 250,
            }
            assert len({r["group_id"] for r in assigned if r["track"] == "paired"}) == 75
            assert all(eligible[k] in assigned for k in part.histories)
            assert len(part.decisions) == 3 * len(part.histories)
            slots.extend(part.metadata(2200, i, RUN)["slots"])
        assert sorted(slots) == list(range(2200 + 3 * size))


def test_directory_lock_fallback_and_conflicts(tmp_path, monkeypatch):
    import errno
    import fcntl
    import os
    import stat
    import tempfile

    original = fcntl.flock
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    def network_volume(fd, flags):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EBADF, "directory cannot take an exclusive lock")
        original(fd, flags)

    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr(fcntl, "flock", network_volume)
        with study._lock(tmp_path), pytest.raises(BlockingIOError), study._lock(tmp_path):
            pytest.fail("A second writer entered an active directory")
