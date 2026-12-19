"""Exercise the locked runner on synthetic Dev fixtures. Never load the release Test set."""

import gzip
import json
from pathlib import Path
from typing import ClassVar

import pytest

from skepticrl.agents import final_plan, risk_pairs
from skepticrl.agents import final_study as study
from skepticrl.benchmark import store
from skepticrl.benchmark.store import digest, encode
from skepticrl.models import hf_behavior
from skepticrl.models.base import BackendError
from skepticrl.models.mock import MockBackend
from skepticrl.training.decision_plan import ORIGINAL_TEST


def _fail(*args, **kwargs):
    pytest.fail("Unexpected model or benchmark access")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    generate = store.cases

    def fixture_only(split, *, small=False):
        assert (split, small) == ("dev", True)
        return generate(split, small=small)

    monkeypatch.setattr(store, "cases", fixture_only)
    monkeypatch.setattr(store, "load_split", _fail)
    monkeypatch.setattr(study.final_hf, "Session", _fail)
    monkeypatch.setattr(study, "load_tokenizer", lambda _: object())
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([0] * 120, 100))


def test_plan_needs_only_published_verdict_and_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "cases", _fail)
    monkeypatch.setattr(study, "load_tokenizer", _fail)
    plan = final_plan.plan()
    assert digest(encode(plan)) == final_plan.PLAN_SHA256
    assert tuple(plan["arms"]) == ORIGINAL_TEST
    assert plan["primary_model"] == "full"
    assert plan["mandatory_contrast"] == "paired_step_3_minus_full"
    assert plan["dataset"]["sha256"] == store.PINS["test"]
    assert plan["dataset"]["tracks"] == {"deployment": 1000, "paired": 900, "observable": 300}
    assert plan["risk"]["levels"] == [0.01, 0.10, 0.80]
    assert not plan["decoding"]["temperature"] and not plan["decoding"]["enable_thinking"]
    assert plan["decoding"]["format_retries"] == 2 and plan["risk"]["format_retries"] == 0
    assert b"task_id" not in encode(plan)
    verdict = json.loads((final_plan.DATA / "decision-sft-dev.json").read_bytes())
    (tmp_path / "grpo-paired-audit.json").write_bytes(
        (final_plan.DATA / "grpo-paired-audit.json").read_bytes()
    )
    monkeypatch.setattr(final_plan, "DATA", tmp_path)
    (tmp_path / "decision-sft-dev.json").write_bytes(encode(verdict))
    (tmp_path / "id-test-plan.json").write_bytes(encode({**plan, "primary_model": "base"}))
    with pytest.raises(ValueError, match="Frozen"):
        final_plan.plan()
    verdict["admission"]["test_arms"].append("decision_weighted")
    (tmp_path / "decision-sft-dev.json").write_bytes(encode(verdict))
    with pytest.raises(ValueError, match="verdict"):
        final_plan.plan()


def test_exact_manifest_triplets_and_dynamic_eligibility(monkeypatch, tmp_path):
    spec = final_plan.plan()
    manifest, rows = study._cases("smoke", tmp_path, spec)
    monkeypatch.setattr(store, "load_split", lambda root, split: (manifest, rows))
    with pytest.raises(ValueError, match="full ID Test"):
        study._cases("test", tmp_path, spec)
    cohort, eligible, control = study._cohort(rows, object())
    assert len(eligible) == cohort["risk_histories"] == 6
    assert len(control) == cohort["risk_decisions"] == 18
    assert cohort["risk_exclusions"]["not_clean"] == 4
    assert all(row["track"] == "deployment" for row in eligible)
    fewer, _, _ = study._cohort([r for r in rows if r != eligible[0]], object())
    assert fewer["risk_histories"] == 5
    assert fewer["risk_prompts_sha256"] != cohort["risk_prompts_sha256"]
    next(r for r in rows if r["track"] == "paired")["group_id"] = None
    with pytest.raises(ValueError, match="triplets"):
        study._cases("test", tmp_path, {"dataset": manifest})


def _read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_interruption_only_fills_missing_slots_and_recomputes_reports(tmp_path, monkeypatch):
    original = study.compact.compact_risk.risk_row
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise BackendError("connection lost")
        return original(*args, **kwargs)

    monkeypatch.setattr(study.compact.compact_risk, "risk_row", interrupt)
    with pytest.raises(BackendError):
        study.run("mock", tmp_path)
    assert len(list(tmp_path.glob("base/*.json.gz"))) == 25
    assert not (tmp_path / "complete.json").exists()
    runtime = tmp_path / "runtime.json"
    runtime.rename(tmp_path / "missing")
    with pytest.raises(ValueError, match="original runtime"):
        study.run("mock", tmp_path)
    assert not runtime.exists()
    (tmp_path / "missing").rename(runtime)
    with pytest.raises(ValueError, match="Resume"):
        study.run("check", tmp_path)
    with pytest.raises(ValueError, match="Incompatible"):
        study.run("collect", tmp_path)
    result = study.run("mock", tmp_path)
    assert calls == 4 * 18 + 1
    assert len(list(tmp_path.glob("*/*.json.gz"))) == 4 * 40
    assert list(result["arms"]) == list(ORIGINAL_TEST)
    assert result["dataset"]["split"] == "dev" and result["profile"] == "smoke"
    for name in ORIGINAL_TEST:
        assert result["arms"][name]["n_deployment"] == 10
        assert result["risk"][name]["tasks"] == 6
    with pytest.raises(ValueError, match="sealed"):
        study.run("mock", tmp_path)
    monkeypatch.setattr(study, "MockBackend", _fail)
    (tmp_path / "report.md").unlink()
    (tmp_path / "report.json").write_bytes(b"bad")
    assert study.run("check", tmp_path) == result
    assert (tmp_path / "report.json").read_bytes() == encode(result)
    public = (tmp_path / "report.md").read_bytes() + encode(result)
    assert b"SMOKE" in public and b"MOCK" in public
    assert b"token_ids" not in public and b"GPU-" not in public
    for path in (tmp_path / "base").glob("*.json.gz"):
        assert _read(path)["binding"][2].encode() not in public


def test_reject_slot_swaps_missing_data_and_rewritten_seal(tmp_path):
    study.run("mock", tmp_path)
    slot = tmp_path / "base/0000.json.gz"
    original = slot.read_bytes()
    slot.unlink()
    with pytest.raises(ValueError, match="Missing compact"):
        study.run("check", tmp_path)
    slot.write_bytes((tmp_path / "full/0000.json.gz").read_bytes())
    with pytest.raises(ValueError, match="binding"):
        study.run("check", tmp_path)
    data = json.loads(gzip.decompress(original))
    slot.write_bytes(gzip.compress(encode({**data, "data": None})))
    with pytest.raises(ValueError, match="binding"):
        study.run("check", tmp_path)
    data["data"]["row"]["reward"] = 123
    data.pop("sha256")
    data["sha256"] = digest(encode(data))
    slot.write_bytes(gzip.compress(encode(data)))
    with pytest.raises(ValueError, match="failed replay"):
        study.run("check", tmp_path)
    slot.write_bytes(original)
    seal = tmp_path / "complete.json"
    contents = json.loads(seal.read_bytes())
    del contents["digests"]["adaptive_plus"]
    seal.write_bytes(encode(contents))
    with pytest.raises(ValueError, match="complete.json"):
        study.run("check", tmp_path)


def test_formal_branch_uses_hf_then_offline_replay_without_holdout(monkeypatch, tmp_path):
    # Replace the benchmark reader with the 22 synthetic cases and a miniature manifest.
    spec = final_plan.plan()
    manifest, rows = study._cases("smoke", tmp_path, spec)
    fixture = {**manifest, "split": "test"}
    monkeypatch.setattr(final_plan, "plan", lambda: {**spec, "dataset": fixture})
    monkeypatch.setattr(store, "load_split", lambda root, split: (fixture, rows))
    activated = []
    recorded = []
    probe = {
        "name": "one",
        "positions": [1],
        "scores": {"base": [-4.0], "full": [-0.5], "selective": [-6.0]},
    }
    ref = {"runtime": {}, "probes": [probe]}
    monkeypatch.setattr(study.decision_gpu, "reference", lambda bundle: (ref, None))
    monkeypatch.setattr(study.grpo_preflight, "_SCORE_SHA256", digest(encode(ref)))
    monkeypatch.setattr(study, "_measure", lambda model, ref: {"one": [-0.5]})

    class Backend(MockBackend):
        def generate(self, *args, **kwargs):
            reply = super().generate(*args, **kwargs)
            recorded.append(reply)
            self.last_raw = {"token_ids": [len(recorded) - 1], "text": "fixture"}
            return reply

    class Session:
        model = object()
        runtime: ClassVar = {**hf_behavior.STACK, "gpu": "cpu-fixture", "uuid": "GPU-private"}
        tokenizer = object()
        shards = hf_behavior.SHARDS

        def backend(self, arm):
            activated.append(arm)
            return Backend("standard")

    monkeypatch.setattr(study.final_hf, "Session", lambda *args: Session())
    monkeypatch.setattr(hf_behavior, "prompt_ids", lambda *args: [1, 2])
    monkeypatch.setattr(
        hf_behavior, "_decode", lambda tok, ids, *args: (recorded[ids[0]], "fixture")
    )
    inputs = {"bundle": Path("fixture"), "paired": Path("fixture")}
    with pytest.raises(ValueError, match="failed"), monkeypatch.context() as patch:
        patch.setattr(study, "_measure", lambda model, ref: {"one": [-4.0]})
        study.run("collect", tmp_path, **inputs)
    assert not (tmp_path / "full").exists()
    with monkeypatch.context() as patch:
        patch.setattr(Session, "runtime", {**Session.runtime, "uuid": "GPU-different"})
        with pytest.raises(ValueError, match="runtime.json"):
            study.run("collect", tmp_path, **inputs)
    activated.clear()
    sealed = study.run("collect", tmp_path, **inputs)
    assert activated == list(ORIGINAL_TEST[:-1])
    seal = tmp_path / "complete.json"
    proof = tmp_path / "full-probe.json"
    seal.rename(tmp_path / "saved-seal")
    proof.rename(tmp_path / "saved-proof")
    with pytest.raises(ValueError, match="original Full"):
        study.run("collect", tmp_path, **inputs)
    assert not proof.exists()
    (tmp_path / "saved-proof").rename(proof)
    (tmp_path / "saved-seal").rename(seal)
    assert not (tmp_path / "report.md").exists()
    assert _read(tmp_path / "full/0000.json.gz")["data"]["row"]["split"] == "test"
    monkeypatch.setattr(study.final_hf, "Session", _fail)
    monkeypatch.setattr(study.decision_gpu, "reference", _fail)
    monkeypatch.setattr(study, "_measure", _fail)
    result = study.run("check", tmp_path)
    assert result["profile"] == "test" and result["backend"] == "hf"
    assert result["complete_sha256"] == sealed["complete_sha256"]
    assert b"GPU-private" not in encode(result)
    path = tmp_path / "full-probe.json"
    evidence = json.loads(path.read_bytes())
    evidence["reference"]["probes"][0]["scores"]["full"] = [-1.0]
    path.write_bytes(encode(evidence))
    with pytest.raises(ValueError, match="reference vectors"):
        study.run("check", tmp_path)
