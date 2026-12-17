"""Endpoint identity, paired scoring, and offline replay without cloud credentials."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import grpo_compare as compare
from skepticrl.training import grpo_panel as panel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source():
    rows = [
        dict(
            k,
            checked=k["kind"] == "high",
            outcome="count_orders" if k["kind"] == "high" else "compute",
        )
        for k in panel.panel_keys()[:64]
    ]
    after = deepcopy(rows)
    after[0].update(checked=True, outcome="count_orders")
    return {
        "reloaded_sha256": "saved",
        "smoke_sha256": "verified",
        "panels": {"before": {"rows": rows}, "after": {"rows": after}},
    }


def test_frozen_source_rejects_other_pilot_or_altered_config(monkeypatch, tmp_path, source):
    (tmp_path / "adapter").mkdir()
    config = tmp_path / "adapter/adapter_config.json"
    config.write_bytes(b"original")
    monkeypatch.setattr(compare, "PILOT_SHA", digest(encode(source)))
    monkeypatch.setattr(compare, "CONFIG_SHA", digest(b"original"))

    def verified(root, *, smoke):
        assert root == tmp_path and smoke == "smoke"
        return source

    monkeypatch.setattr(compare.pilot, "check", verified)
    assert compare.source(tmp_path, "smoke") == source
    config.write_bytes(b"changed")
    with pytest.raises(ValueError, match="configuration"):
        compare.source(tmp_path, "smoke")
    source["reloaded_sha256"] = "another"
    with pytest.raises(ValueError, match="seven-update"):
        compare.source(tmp_path, "smoke")


def test_pilot_digest_matches_public_audit():
    data = json.loads((ROOT / "docs/data/grpo-pilot-audit.json").read_bytes())
    assert data["source_sha256"] == compare.PILOT_SHA
    assert data["training"]["updates"] == 7
    frozen = json.loads((ROOT / "docs/data/grpo-endpoint-plan.json").read_bytes())
    assert frozen["pilot_sha256"] == compare.PILOT_SHA
    assert frozen["policy_sha256"]["full"] == compare.pilot.FULL_TENSORS
    assert frozen["pilot_config_sha256"] == compare.CONFIG_SHA
    assert frozen["continuous"] == compare.continuous.protocol()
    assert frozen["bootstrap"] == compare.paired.protocol()


@pytest.fixture
def fixture_run(source, monkeypatch, tmp_path):
    class Toy:
        arm = "full"

        def eval(self):
            return self

        def unload(self):
            return "bare"

    def attach(model, path):
        assert model == "bare" and path == tmp_path / "adapter"
        m = Toy()
        m.arm = "pilot"
        return m

    def collect(model, tokenizer):
        rows = []
        for key in panel.panel_keys()[:64]:
            scores = dict.fromkeys(compare.continuous.TOOLS, -3.0)
            scores["compute"] = -2.0 if model.arm == "full" else -4.0
            rows.append({"kind": key["kind"], "case_id": key["case_id"], "scores": scores})
        return rows

    def validate(report):
        if report != {"passed": True, "candidate_runtime": {"gpu": "fixture"}}:
            raise ValueError("bad gate")

    monkeypatch.setattr(
        compare.gate,
        "load_verified_full",
        lambda path: (Toy(), None, {"passed": True, "candidate_runtime": {"gpu": "fixture"}}),
    )
    monkeypatch.setattr(compare.gate, "validate_preflight", validate)
    monkeypatch.setattr(compare, "attach_starting_adapter", attach)
    monkeypatch.setattr(
        compare, "_active_digest", lambda m: compare.plan(source)["policy_sha256"][m.arm]
    )
    monkeypatch.setattr(compare.continuous, "collect", collect)
    dest = tmp_path / "scores"
    compare.run(source, tmp_path, tmp_path, dest)
    return dest


def test_offline_replay_and_immutable_results(source, tmp_path, fixture_run):
    report = compare.check(source, fixture_run)
    assert report["summary"]["archived_low_switches"]["n"] == 1
    assert report["summary"]["change"]["low"]["p_check"]["mean"] > 0
    assert "1/32" in compare.render(report)
    assert "case_id" not in compare.render(report)
    with pytest.raises(ValueError, match="fresh"):
        compare.run(source, tmp_path, tmp_path, fixture_run)
    (fixture_run / "report.md").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        compare.check(source, fixture_run)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("sha", "policy digest"),
        ("missing", "complete continuous"),
        ("mass", "probability mass"),
        ("summary", "summary mismatch"),
        ("raw", "summary mismatch"),
        ("plan", "plan mismatch"),
        ("preflight", "bad gate"),
        ("text", "text mismatch"),
    ],
)
def test_recomputes_even_with_resealed_artifacts(source, fixture_run, bad, reason):
    path = fixture_run / "report.json"
    report = json.loads(path.read_bytes())
    pilot = report["arms"]["pilot"]
    if bad == "sha":
        pilot["policy_sha256"] = compare.pilot.FULL_TENSORS
    elif bad == "missing":
        pilot["rows"].pop()
    elif bad == "mass":
        pilot["rows"][0]["scores"]["compute"] = 0.0
    elif bad == "summary":
        report["summary"]["change"]["gap"]["p_check"]["ci95"][0] = -1.0
    elif bad == "raw":
        pilot["rows"][0]["scores"]["compute"] = -1.1
    elif bad == "plan":
        report["plan"]["continuous"]["pairs"] = 1
    elif bad == "preflight":
        report["preflight"]["passed"] = False
    else:
        (fixture_run / "report.md").write_text("changed")
    path.write_bytes(encode(report))
    (fixture_run / "complete.json").write_bytes(encode(compare._manifest(fixture_run)))
    with pytest.raises(ValueError, match=reason):
        compare.check(source, fixture_run)


def test_tiny_qwen_switches_unmerged_adapters_and_scores_all_pairs(source, tmp_path, monkeypatch):
    pytest.importorskip("trl", minversion="1.20.0")
    import torch

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_grpo_step import tiny_policy

    model, tok, _ = tiny_policy()
    other = deepcopy(model)
    with torch.no_grad():
        for name, p in other.named_parameters():
            if "lora_B" in name:
                p.add_(0.125)
    source["reloaded_sha256"] = compare._active_digest(other)
    monkeypatch.setattr(compare.pilot, "FULL_TENSORS", compare._active_digest(model))
    other.save_pretrained(
        tmp_path / "adapter", safe_serialization=True, save_embedding_layers=False
    )
    monkeypatch.setattr(
        compare.gate,
        "load_verified_full",
        lambda b: (model, tok, {"candidate_runtime": {"gpu": "tiny"}}),
    )
    monkeypatch.setattr(compare.gate, "validate_preflight", lambda r: None)
    suffixes = [[3], [4, 5], [6, 7], [8, 9, 10]]
    batch = {
        k: {"token_ids": [11, 12, *s], "positions": list(range(2, 2 + len(s)))}
        for k, s in zip(compare.continuous.TOOLS, suffixes, strict=True)
    }
    monkeypatch.setattr(compare.continuous, "_inputs", lambda t: [batch] * 64)
    with pytest.raises(ValueError, match="Wrong active"):
        compare._measure(model, tok, "pilot", source["reloaded_sha256"])
    dest = tmp_path / "scores"
    compare.run(source, tmp_path, tmp_path, dest)
    arms = compare.check(source, dest)["arms"]
    assert arms["pilot"]["rows"] != arms["full"]["rows"]
    assert arms["pilot"]["rows"] == compare.continuous.collect(other, tok)
