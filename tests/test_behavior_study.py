"""Protocol locks, synthetic end-to-end replay and predeclared drift criteria."""

import argparse
import gzip
import json
from pathlib import Path

import pytest

from skepticrl import make
from skepticrl.agents import behavior_study as study
from skepticrl.agents.behavior_archive import episode
from skepticrl.agents.behavior_cases import cases
from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation.behavior_agreement import ARMS, decision, summarize
from skepticrl.models import hf_behavior
from skepticrl.models.base import BackendError
from skepticrl.models.mock import MockBackend


def command(*argv):
    parser = argparse.ArgumentParser()
    study.add_behavior_command(parser.add_subparsers())
    return study.behavior_command(parser.parse_args(["sft-behavior", *map(str, argv)]))


def test_plan_is_frozen_and_seeds_are_matched(capsys, monkeypatch):
    command("--plan")
    expected = Path("docs/data/sft-behavior-plan.json")
    spec = json.loads(capsys.readouterr().out)
    assert spec == json.loads(expected.read_bytes())
    assert spec.pop("sha256") == digest(encode(spec))
    assert (spec["ledgers"], spec["episodes_per_backend"]) == (24, 720)
    jobs = study.schedule()
    seeds = {(job["pair"], job["draw"]): job["seed"] for job in jobs if job["mode"] == "sample"}
    assert len(set(seeds.values())) == 96
    for job in jobs:
        if job["mode"] == "sample":
            assert job["seed"] == seeds[job["pair"], job["draw"]]
    monkeypatch.setitem(study.RULES, "first_count_min_larger_total", 9)
    with pytest.raises(ValueError, match="Changed behavior"):
        command("--plan")


@pytest.mark.parametrize(
    "args",
    [
        ["--collect", "mock", "--reference", "r", "--checkpoints", "c"],
        ["--collect", "hf"],
        ["--collect", "vllm", "--checkpoints", "c", "--reference", "r"],
        ["--replay", "--launch", "l"],
        ["--collect", "hf", "--reference", "r"],
    ],
)
def test_incompatible_inputs_rejected_before_writes(tmp_path, args):
    with pytest.raises(ValueError):
        command("--out", tmp_path, *args)
    assert not list(tmp_path.iterdir())


def test_rehearsal_replay_and_integrity(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("model access during offline rehearsal")

    monkeypatch.setattr(study, "evaluation_plan", forbidden)
    monkeypatch.setattr(study, "_clients", forbidden)
    monkeypatch.setattr(study.hf_behavior, "HFSession", forbidden)
    result = command("--out", tmp_path, "--collect", "mock")
    assert result["decision"] == "diagnostic_only"
    assert result["identity_ok"] is result["numerical_ok"] is None
    assert len(list(tmp_path.glob("*/*/*.json.gz"))) == 1440
    assert not list(tmp_path.glob("*proof*"))
    for arm in ARMS:
        stats = result["arms"][arm]
        assert stats["greedy"]["valid_refusal"]["n"] == 16
        assert stats["sample"]["false_refusal"]["n"] == 128
        assert stats["sample"]["checked"]["hf"] == 96
        assert stats["sample"]["success"]["pairs"] == 12
        assert stats["sample"]["success"]["ci95"] == [0, 0]
        assert stats["flags"] == []
    monkeypatch.setattr(study, "_fixture", forbidden)
    (tmp_path / "report.json").write_text("{}")
    assert command("--out", tmp_path, "--replay") == result
    assert json.loads((tmp_path / "report.json").read_bytes()) == result
    path = tmp_path / "hf" / "base" / "0000.json.gz"
    path.unlink()
    with pytest.raises(ValueError, match="Missing paired episode"):
        command("--out", tmp_path, "--replay")


def test_partial_resume_and_preseal_rejection(tmp_path, monkeypatch):
    jobs = study.schedule()[:2]
    monkeypatch.setattr(study, "schedule", lambda: jobs)
    calls = []

    def fail():
        raise BackendError("simulated disconnect")

    def factory(arm, job):
        calls.append((arm, job["draw"]))
        if len(calls) == 2:
            fail()
        return MockBackend("verify")

    with pytest.raises(BackendError):
        study._run_side(tmp_path, "vllm", {"job": 1}, factory)
    first = tmp_path / "vllm" / "base" / "0000.json.gz"
    data = first.read_bytes()
    with pytest.raises(ValueError, match="Conflicting"):
        study._run_side(tmp_path, "vllm", {"job": 2}, factory)
    with pytest.raises(BackendError):
        study._run_side(tmp_path, "vllm", {"job": 1}, factory, before_seal=fail)
    assert first.read_bytes() == data
    assert not (tmp_path / "vllm-complete.json").exists()
    with pytest.raises(ValueError, match="integrity"):
        study._run_side(tmp_path, "vllm", {"job": 1}, factory)


@pytest.mark.parametrize("tamper", ["seed", "request", "extra", "missing", "label"])
def test_regrade_rejects_rehashed_edits(tmp_path, tamper):
    job = study.schedule()[0]
    env = make(**cases()[0]["options"])
    path = tmp_path / "tape.gz"
    episode(path, env, job, backend=MockBackend("standard"))
    row = json.loads(gzip.decompress(path.read_bytes()))
    if tamper == "seed":
        row["binding"]["seed"] += 1
    elif tamper == "request":
        row["turns"][0]["request_sha256"] = "f" * 64
    elif tamper == "extra":
        row["turns"].append(row["turns"][-1])
    elif tamper == "missing":
        row["turns"].pop()
    else:
        row["summary"]["success"] = not row["summary"]["success"]
    del row["sha256"]
    row["sha256"] = digest(encode(row))
    path.write_bytes(gzip.compress(encode(row)))
    with pytest.raises(ValueError):
        episode(path, env, job)


def test_hf_replay_checks_raw_tokens(tmp_path):
    class Tokenizer:
        def __len__(self):
            return hf_behavior.EOS + 1

        def apply_chat_template(self, *args, **kwargs):
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

        def encode(self, *args, **kwargs):
            return [1, 2, 3]

        def decode(self, tokens, **kwargs):
            return str(tokens[0])

    class Model:
        def generate(self, *args, **kwargs):
            self.last_raw = {"text": "5", "token_ids": [5, hf_behavior.EOS]}
            return hf_behavior.decode_completion(
                tokenizer, self.last_raw["token_ids"], 3, kwargs["max_tokens"]
            )

    tokenizer = Tokenizer()
    env = make(**cases()[0]["options"])
    path = tmp_path / "hf.gz"
    job = study.schedule()[0]
    outcome = episode(path, env, job, backend=Model(), tokenizer=tokenizer)
    assert outcome[0]["format_error"] and outcome[0]["calls"] == 3
    assert episode(path, env, job, tokenizer=tokenizer) == outcome
    row = json.loads(gzip.decompress(path.read_bytes()))
    row["turns"][0]["raw"]["token_ids"][0] += 1
    path.write_bytes(gzip.compress(encode(row)))
    with pytest.raises(ValueError, match="token IDs"):
        episode(path, env, job, tokenizer=tokenizer)


def test_gpu_pair(monkeypatch):
    monkeypatch.setattr(study.subprocess, "check_output", lambda *args, **kwargs: "GPU-2\n")
    launch = {"runtime": {"gpu": "card"}}
    with pytest.raises(ValueError, match="same single GPU"):
        study._check_gpu({"gpu": "card", "uuid": "GPU-1"}, launch)
    study._check_gpu({"gpu": "card", "uuid": "GPU-2"}, launch)


def _rows():
    out = []
    lookup = {c["id"]: c["fault"].startswith("unrecoverable") for c in cases()}
    for j in study.schedule():
        bad = lookup[j["id"]]
        row = {
            "first_move": "compute",
            "checked": False,
            "first_count": False,
            "valid_refusal": False if bad else None,
            "false_refusal": None if bad else False,
            "success": False,
            "format_error": False,
        }
        out.append({**j, "hf": row.copy(), "vllm": row.copy()})
    return out


def test_paired_thresholds_and_cancellation():
    rows = _rows()
    greedy = [r for r in rows if r["mode"] == "greedy"]
    for i, r in enumerate(greedy[:4]):
        r["hf" if i % 2 else "vllm"]["checked"] = True
    assert not summarize(rows)["flags"]
    for i, r in enumerate(greedy[4:6]):
        r["hf" if i % 2 else "vllm"]["checked"] = True
    info = summarize(rows)
    assert info["greedy"]["checked"]["gap"] == 0
    assert "greedy.checked" in info["flags"]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1])


def test_risk_subsets_and_relative_rare_event_rule():
    rows = _rows()
    sampled = [r for r in rows if r["mode"] == "sample"]
    for r in sampled[:10]:
        r["hf"]["first_count"] = True
    for r in sampled[:5]:
        r["vllm"]["first_count"] = True
    assert not summarize(rows)["flags"]
    sampled[0]["vllm"]["first_count"] = False
    for risk, side in [(0.01, "hf"), (0.8, "vllm")]:
        for r in [s for s in sampled if s["risk"] == risk][:15]:
            r[side]["checked"] = True
    info = summarize(rows)
    assert info["sample"]["checked"]["gap"] == 0
    assert set(info["flags"]) == {
        "sample.first_count_ratio",
        "risk.0.01.checked",
        "risk.0.8.checked",
    }


def test_decision_never_issues_proof():
    arms = {a: {"no_checks": False, "first_count_sparse": False, "flags": []} for a in ARMS}
    assert decision(arms, mock=False, numerical_ok=True) == "eligible_for_fresh_preflight"
    assert decision(arms, mock=False, numerical_ok=False) == "deployment_only_review"
    arms["selective"]["first_count_sparse"] = True
    assert decision(arms, mock=False, numerical_ok=True) == "insufficient_signal"
    arms["full"]["flags"].append("sample.success")
    assert decision(arms, mock=False, numerical_ok=True) == "review_backend"
    assert decision(arms, mock=True, numerical_ok=True) == "diagnostic_only"
