"""Offline checks of the two-arm collection protocol, including interrupted collection."""

import gzip
import json
from types import SimpleNamespace

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation.continuous_risk import TOOLS
from skepticrl.training import decision_collection as dc
from skepticrl.training.decision_plan import ARMS
from skepticrl.training.dialogue import json_line
from skepticrl.training.qwen_tokens import EOS


class _Tokenizer:
    def __len__(self):
        return EOS + 1

    def decode(self, ids, **kwargs):
        return "test"


def _reply(arm, wire):
    return {
        "request_sha256": digest(wire),
        "scores": dict.fromkeys(TOOLS, -float(ARMS[arm] + 1)),
        "tokens": [ARMS[arm], EOS],
    }


@pytest.fixture
def study(tmp_path, monkeypatch):
    wires = [json_line({"messages": [i], "tools": [], "generate": True}) for i in range(3)]
    cases = [{"task_id": "task"}]
    handoff = {"sha256": "pair"}
    proof = {"runtime": {"uuid": "GPU-example"}, "handoff": handoff}
    session = SimpleNamespace(proof=proof, backend=lambda arm: arm)
    monkeypatch.setattr(dc, "CHUNK", 2)
    monkeypatch.setattr(dc, "prompt_ids", lambda *args: [1])
    monkeypatch.setattr(dc.decision_gpu, "_measure", _reply)
    monkeypatch.setattr(dc.decision_session, "check_proof", lambda proof: None)
    monkeypatch.setattr(
        dc.compact,
        "_dev_row",
        lambda case, arm, tok, saved: saved or {"row": [case["task_id"], arm]},
    )
    return (tmp_path / "results", wires, cases, _Tokenizer(), handoff), session


def test_plan_and_input_identity(tmp_path, monkeypatch):
    plan = dc.plan()
    assert plan["checkpoint"] == 48
    assert plan["arms"] == ["continued_full", "decision_weighted"]
    assert plan["per_arm"] == {"train": 1291, "validation": 67, "risk": 1047, "episodes": 200}
    path = tmp_path / "requests.jsonl"
    path.write_bytes(b"1\n2\n")
    monkeypatch.setattr(dc, "N", 2)
    monkeypatch.setattr(dc, "REQUESTS", digest(path.read_bytes()))
    assert dc.inputs(path) == [b"1\n", b"2\n"]
    path.write_bytes(b"2\n1\n")
    with pytest.raises(ValueError, match="ordering"):
        dc.inputs(path)


def test_resume_only_missing_chunks_and_recheck_sealed_output(study, monkeypatch):
    args, session = study
    out, wires, *_ = args
    calls = []

    def measure(arm, wire):
        calls.append((arm, wire))
        if len(calls) == 3:
            raise InterruptedError
        return _reply(arm, wire)

    monkeypatch.setattr(dc.decision_gpu, "_measure", measure)
    with pytest.raises(InterruptedError):
        dc._study(*args, session=session)
    assert not (out / "complete.json").exists()
    with pytest.raises(ValueError, match="seal"):
        dc._study(*args)
    session.proof["runtime"]["uuid"] = "GPU-different"
    with pytest.raises(ValueError, match="Conflicting experiment"):
        dc._study(*args, session=session)
    session.proof["runtime"]["uuid"] = "GPU-example"
    result = dc._study(*args, session=session)
    assert calls[3:] == [("continued_full", wires[2]), *(("decision_weighted", w) for w in wires)]
    assert result[0]["continued_full"] != result[0]["decision_weighted"]
    assert dc._study(*args) == result
    assert len(calls) == 7
    with pytest.raises(ValueError, match="sealed"):
        dc._study(*args, session=session)
    with pytest.raises(ValueError, match="different continuation"):
        dc._study(*args[:-1], {})


@pytest.mark.parametrize(
    "damage", ["swapped", "wrong_hash", "score", "tokens", "extra", "missing", "seal"]
)
def test_tamper_after_seal(study, damage):
    args, session = study
    dc._study(*args, session=session)
    out = args[0]
    folder = out / "continued_full"
    target = folder / "d-0000.json.gz"
    if damage == "swapped":
        target.write_bytes((out / "decision_weighted" / target.name).read_bytes())
    elif damage == "extra":
        (folder / "0001.json.gz").write_bytes(b"unused")
    elif damage == "missing":
        (folder / "0000.json.gz").unlink()
    elif damage == "seal":
        (out / "complete.json").write_bytes(b"{}")
    else:
        slot = json.loads(gzip.decompress(target.read_bytes()))
        row = slot["data"][0]
        if damage == "wrong_hash":
            row["request_sha256"] = "different"
        elif damage == "score":
            row["scores"]["compute"] = -4.0
        else:
            row["tokens"] = [EOS, EOS]
        # Even a recomputed slot digest must match the ordered comparison seal.
        del slot["sha256"]
        slot["sha256"] = digest(encode(slot))
        target.write_bytes(gzip.compress(encode(slot)))
    with pytest.raises(ValueError):
        dc._study(*args)


def test_smoke_runs_both_arms_without_creating_a_verdict(study, monkeypatch):
    (out, wires, cases, tokenizer, _), session = study
    monkeypatch.setattr(dc, "SFT", 3)
    monkeypatch.setattr(dc.compact, "_smoke", lambda cases: cases)
    session.tokenizer = tokenizer
    calls = []
    session.backend = lambda arm: calls.append(arm) or arm
    dc._smoke(session, wires * 2, cases)
    assert calls == list(ARMS)
    assert not out.exists()
