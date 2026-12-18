"""Offline integrity, coverage and first-action checks for the SFT diagnostic."""

import json
from types import SimpleNamespace

import pytest

from skepticrl.agents import risk_calls
from skepticrl.benchmark.store import digest
from skepticrl.models import hf_behavior as hf
from skepticrl.training import decision_gpu as gpu
from skepticrl.training import decision_inputs as local
from skepticrl.training.dialogue import json_line
from skepticrl.training.qwen_tokens import EOS


def _wire(i, generate):
    return local._wire(SimpleNamespace(messages=[{"content": str(i)}], tools=[]), generate)


@pytest.fixture
def sample(monkeypatch):
    lines = [_wire(i, i < 2) for i in range(3)]
    for k, v in {
        "COUNT": 3,
        "GENERATE": 2,
        "CHUNK": 2,
        "REQUESTS": digest(b"".join(lines)),
    }.items():
        monkeypatch.setattr(gpu, k, v)
    monkeypatch.setattr(gpu, "_gate", lambda ref, scores: scores == ref)
    return lines, {**hf.STACK, "gpu": "fake", "uuid": "GPU-0"}


def _fake(backend, wire):
    return {
        "request_sha256": digest(wire),
        "scores": dict.fromkeys(risk_calls.TOOLS, -2.0),
        "tokens": [EOS] if json.loads(wire)["generate"] else None,
    }


def test_collector_resumes_complete_chunks_and_validates_archive(tmp_path, sample, monkeypatch):
    lines, runtime = sample
    path = tmp_path / "requests"
    path.write_bytes(b"".join(lines))
    assert gpu._inputs(path) == lines
    path.write_bytes(b"".join(lines[::-1]))
    with pytest.raises(ValueError, match="request stream"):
        gpu._inputs(path)
    root = tmp_path / "results"
    measured = []

    def measure(backend, wire):
        if wire == lines[2] and len(measured) == 2:
            measured.append(None)
            raise RuntimeError("disconnect")
        measured.append(wire)
        return _fake(backend, wire)

    monkeypatch.setattr(gpu, "_measure", measure)
    with pytest.raises(RuntimeError, match="disconnect"):
        gpu._collect(root, lines, None, runtime, {"probe": 1})
    assert not (root / "complete.json").exists()
    with pytest.raises(ValueError, match="Resume"):
        gpu._collect(root, lines, None, {**runtime, "uuid": "GPU-1"}, {"probe": 1})
    gpu._collect(root, lines, None, runtime, {"probe": 1})
    assert measured == [*lines[:2], None, lines[-1]]
    records, gate, _ = gpu.verify(root, lines, {"probe": 1})
    assert gate and records[-1]["tokens"] is None
    with pytest.raises(ValueError, match="binding"):
        gpu.verify(root, lines[::-1], {"probe": 1})
    chunk = root / "00002.jsonl"
    chunk.write_bytes(chunk.read_bytes().replace(b"-2.0", b"-3.0"))
    with pytest.raises(ValueError, match="archive changed"):
        gpu.verify(root, lines, {"probe": 1})
    chunk.unlink()
    with pytest.raises(ValueError, match="chunks"):
        gpu.verify(root, lines, {"probe": 1})


def test_wrong_token_coverage_and_duplicate_dev_greedy(sample):
    for wire in sample[0]:
        row = _fake(None, wire)
        row["tokens"] = None if row["tokens"] else [EOS]
        with pytest.raises(ValueError, match="coverage"):
            gpu._check_chunk(json_line(row), [wire])


def test_no_private_metadata_or_forced_opening_at_generation(monkeypatch):
    prefix = [10, 11, 12]
    monkeypatch.setattr(risk_calls, "chat_ids", lambda *args: prefix)
    monkeypatch.setattr(hf, "prompt_ids", lambda *args: prefix)
    monkeypatch.setattr(risk_calls, "probes", lambda *args, **kwargs: kwargs["prefix"] + [5])
    calls = []

    def generate(messages, tools, **kwargs):
        calls.append((messages, tools, kwargs["max_tokens"]))
        return SimpleNamespace(prompt_tokens=3)

    def score(model, candidates):
        assert candidates == [10, 11, 12, 5]
        return dict.fromkeys(risk_calls.TOOLS, -4.0)

    monkeypatch.setattr(gpu.grpo_continuous, "_score", score)
    backend = SimpleNamespace(
        session=SimpleNamespace(tokenizer=None, model=None),
        generate=generate,
        last_raw={"token_ids": [EOS]},
    )
    assert gpu._measure(backend, _wire(1, True))["tokens"] == [EOS]
    assert gpu._measure(backend, _wire(2, False))["tokens"] is None
    assert calls == [([{"content": "1"}], [], risk_calls.MAX_TOKENS)]
    monkeypatch.setattr(hf, "prompt_ids", lambda *args: [11, 10, 12])
    with pytest.raises(ValueError, match="prefixes"):
        gpu._measure(backend, _wire(1, True))


def test_bad_full_scores_do_not_pass():
    probe = {
        "name": "test",
        "positions": [1],
        "scores": {"full": [-1.0], "selective": [-4.0], "base": [-9.0]},
    }
    with pytest.raises(ValueError, match="numerical"):
        gpu._gate({"probes": [probe]}, {"test": [-4.0]})
