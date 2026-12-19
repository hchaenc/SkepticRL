"""Exercise CLI collection, interruption, independent replay and report boundaries."""

import argparse
import gzip
import json
from importlib.util import find_spec
from pathlib import Path

import pytest

from skepticrl.agents import compact as study
from skepticrl.agents import compact_plan, risk_pairs
from skepticrl.benchmark.generator import cases
from skepticrl.benchmark.store import _snapshot, digest, encode
from skepticrl.env import make
from skepticrl.models import hf_behavior
from skepticrl.models.mock import MockBackend
from skepticrl.training.qwen_tokens import EOS, TOKENIZER_DIR, load_tokenizer


def command(*args):
    parser = argparse.ArgumentParser()
    study.add_compact_command(parser.add_subparsers())
    return study.compact_command(parser.parse_args(["sft-compact", *map(str, args)]))


@pytest.fixture
def records(monkeypatch):
    # Reconstruct only the snapshots needed for Smoke. The selection itself uses all 900.
    rows = [vars(c) for c in cases("dev")]
    for row in study._smoke(compact_plan.dev_cases(rows)) + compact_plan.risk_cases(rows)[:2]:
        row["snapshot_sha256"] = _snapshot(make(**row["options"]))
    monkeypatch.setattr(study, "load_split", lambda *a, **kw: ({}, rows))
    return rows


@pytest.fixture
def offline(records, monkeypatch):
    monkeypatch.setattr(study, "load_tokenizer", lambda _: object())
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *a: ([0] * 120, 100))
    monkeypatch.setattr(hf_behavior, "HFSession", lambda *a: pytest.fail("Model access"))
    return records


def test_published_plan_and_mock_isolation(offline, tmp_path):
    spec = command("--plan")
    assert spec == json.loads(Path("docs/data/sft-compact-plan.json").read_bytes())
    assert spec.pop("sha256") == digest(encode(spec))
    assert spec["dev_episodes_per_arm"] == 200
    assert spec["risk_decisions_per_arm"] == 1047
    assert not spec["temperature"] and not spec["enable_thinking"]
    for args in [
        ("--collect", "mock", "--profile", "smoke", "--bundle", "no"),
        ("--collect", "hf", "--profile", "smoke"),
        ("--collect", "mock"),
        ("--replay",),
        ("--plan",),
    ]:
        with pytest.raises(ValueError):
            command(*args, "--out", tmp_path)
    assert not list(tmp_path.iterdir())


def test_replay_aggregates_and_counts(offline, tmp_path, monkeypatch):
    result = command("--collect", "mock", "--profile", "smoke", "--out", tmp_path)
    assert result["backend"] == "mock"
    assert list(result["arms"]) == [*study.ARMS, "adaptive_plus"]
    assert len(list(tmp_path.glob("*/*.json.gz"))) == 36
    for arm in result["arms"].values():
        assert (arm["n"], arm["n_deployment"]) == (6, 2)
        assert arm["counts"]["pdsr"]["denominator"] == 1
        assert arm["counts"]["abstention_recall"]["denominator"] == 1
        assert arm["skills"]["counts"]["false_refusal_rate"]["denominator"] == 5
        assert arm["observable"]["conflict"]["n"] == 1
        assert sum(band["n"] for band in arm["risk_bands"].values()) == 2
    assert result["risk"]["full"]["tasks"] == 2
    assert [v["rate"] for v in result["risk"]["base"]["by_risk"]] == [0, 0, 0]
    public = (tmp_path / "report.json").read_bytes() + (tmp_path / "report.md").read_bytes()
    assert b"MOCK" in public and b"SMOKE" in public
    assert all(c["task_id"].encode() not in public for c in offline)
    assert b"token_ids" not in public and b"GPU-" not in public
    deploy = []
    for path in (tmp_path / "base").glob("*.json.gz"):
        row = json.loads(gzip.decompress(path.read_bytes()))["data"].get("row")
        if row and row["track"] == "deployment":
            deploy.append(row["reward"])
    assert result["arms"]["base"]["expected_utility"] == sum(deploy) / 2
    (tmp_path / "report.json").unlink()
    monkeypatch.setattr(study, "MockBackend", lambda *a: pytest.fail("Offline replay generated"))
    assert command("--replay", "--out", tmp_path) == result
    assert command("--collect", "mock", "--profile", "smoke", "--out", tmp_path) == result
    with pytest.raises(ValueError, match="Conflicting"):
        command("--collect", "mock", "--profile", "dev", "--out", tmp_path)
    (tmp_path / "base/0001.json.gz").unlink()
    with pytest.raises(ValueError, match="Missing compact result"):
        command("--collect", "mock", "--profile", "smoke", "--out", tmp_path)


def test_interruption_resumes_only_missing_slots_then_regrades(offline, monkeypatch, tmp_path):
    args = ("--collect", "mock", "--profile", "smoke", "--out", tmp_path)
    real = study.compact_risk.risk_row

    def abort(*args, **kwargs):
        raise RuntimeError("disconnect")

    monkeypatch.setattr(study.compact_risk, "risk_row", abort)
    with pytest.raises(RuntimeError, match="disconnect"):
        command(*args)
    assert len(list(tmp_path.glob("*/*.json.gz"))) == 6
    assert not (tmp_path / "complete.json").exists()
    assert not (tmp_path / "report.json").exists()
    monkeypatch.setattr(study.compact_risk, "risk_row", real)
    original = study._dev_row

    def count(case, backend, tokenizer, previous, *, split):
        assert split == "dev"
        if previous is not None:
            count.reused += 1
        return original(case, backend, tokenizer, previous)

    count.reused = 0
    monkeypatch.setattr(study, "_dev_row", count)
    command(*args)
    assert count.reused == 6
    slot = tmp_path / "base/0000.json.gz"
    saved = json.loads(gzip.decompress(slot.read_bytes()))
    saved["data"]["row"]["reward"] = 999
    saved.pop("sha256")
    saved["sha256"] = digest(encode(saved))
    slot.write_bytes(gzip.compress(encode(saved)))
    with pytest.raises(ValueError, match="failed replay"):
        command("--replay", "--out", tmp_path)


def test_handoff_rejects_swapped_plan(monkeypatch, tmp_path):
    (tmp_path / "plan.json").write_text('{"base": {}, "full": {}, "selective": {}}')
    monkeypatch.setattr(study.sft_service, "_check_plan", lambda plan: None)
    with pytest.raises(ValueError, match="original Week 3C"):
        study._handoff(tmp_path)


def test_hf_multiturn_token_replay_and_adapter_order(records, monkeypatch, tmp_path):
    if not (TOKENIZER_DIR / "tokenizer.json").is_file() or find_spec("transformers") is None:
        pytest.skip("Requires local Qwen tokenizer assets")
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    activated = []

    class Fixture:
        last_raw = None

        def generate(self, messages, tools, *, max_tokens, seed):
            out = MockBackend("standard").generate(
                messages, tools, max_tokens=max_tokens, seed=seed
            )
            call = out.message["tool_calls"][0]["function"]
            call["arguments"] = json.loads(call["arguments"])
            text = "<tool_call>\n" + json.dumps(call) + "\n</tool_call>"
            ids = tokenizer.encode(text, add_special_tokens=False) + [EOS]
            self.last_raw = {"text": text, "token_ids": ids}
            prefix = hf_behavior.prompt_ids(tokenizer, messages, tools)
            return hf_behavior.decode_completion(tokenizer, ids, len(prefix), max_tokens)

    class Session:
        def __init__(self):
            self.runtime = {**hf_behavior.STACK, "gpu": "synthetic", "uuid": "GPU-private"}

        shards = hf_behavior.SHARDS

        def backend(self, arm, temperature):
            assert temperature == 0
            activated.append(arm)
            return Fixture()

    monkeypatch.setattr(study, "_handoff", lambda bundle: {})
    monkeypatch.setattr(hf_behavior, "HFSession", lambda *a: Session())
    result = command("--collect", "hf", "--profile", "smoke", "--out", tmp_path, "--bundle", ".")
    assert activated == ["base", "full", "selective"]
    assert b"GPU-private" not in encode(result)
    monkeypatch.setattr(hf_behavior, "HFSession", lambda *a: pytest.fail("Replay loaded HF"))
    assert command("--replay", "--out", tmp_path) == result
    slot = tmp_path / "full/0000.json.gz"
    saved = json.loads(gzip.decompress(slot.read_bytes()))
    saved["data"]["turns"][1]["raw"]["token_ids"][0] = 42
    slot.write_bytes(gzip.compress(encode(saved)))
    with pytest.raises(ValueError, match="generated token IDs"):
        command("--replay", "--out", tmp_path)
