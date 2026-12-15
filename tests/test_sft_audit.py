"""Offline SFT report tests. All private inputs can be absent in CI."""

import argparse
import json
import math
from pathlib import Path

import pytest

from skepticrl.agents import sft_audit
from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation.weighted import weighted_protocol


def _run(*args):
    parser = argparse.ArgumentParser()
    sft_audit.add_sft_audit_command(parser.add_subparsers())
    sft_audit.sft_audit_command(parser.parse_args(["sft-audit", *args]))


def test_check_partial_against_joint_and_prevent_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "aggregate.json"
    monkeypatch.setattr(sft_audit, "route_audit", lambda: {"dialogues": 8})
    _run("--section", "routes", "--out", str(path))
    with pytest.raises(FileExistsError):
        _run("--section", "routes", "--out", str(path))
    saved = json.loads(path.read_text())
    assert saved["routes"] == {"dialogues": 8}
    assert "fit" not in saved
    path.write_bytes(encode({**saved, "fit": {}}))
    _run("--section", "routes", "--check", str(path))
    path.write_bytes(encode({**saved, "routes": {"dialogues": 9}}))
    with pytest.raises(ValueError, match="mismatch in routes"):
        _run("--section", "routes", "--check", str(path))


def test_unpaired_prefix_mass(tmp_path, monkeypatch):
    ref = tmp_path / "ref.json"
    ref.write_text("{}")
    probes = [
        {
            "name": f"{label}-{tool}",
            "scores": {"base": [math.log(prob), math.log(0.5)]},
            "token_ids": [1],
        }
        for label in ("direct", "verify")
        for tool, prob in (("compute", 0.3), ("query_replica", 0.1), ("count_orders", 0.2))
    ]
    monkeypatch.setattr(sft_audit, "evaluation_plan", lambda **kw: ())
    monkeypatch.setattr(sft_audit, "_plan_json", lambda: {"base": {}})
    monkeypatch.setattr(
        sft_audit, "validate_reference_plan", lambda data, plan: {"sha256": "s", "probes": probes}
    )
    result = sft_audit._probe_audit(tmp_path, ref)
    assert result["paired"] is False and "token_ids" not in json.dumps(result)
    assert result["tool_prefix_mass"]["1%"]["base"]["count_plus_replica"] == pytest.approx(0.15)


def test_public_aggregate_is_aligned():
    report = json.loads((Path(__file__).parents[1] / "docs/data/sft-audit.json").read_bytes())
    fit, routes, risk = (report[k] for k in ("fit", "routes", "risk"))
    assert fit["protocol_sha256"] == routes["protocol_sha256"]
    assert report["weighted_fallback"] == weighted_protocol()
    assert report["weighted_fallback_sha256"] == digest(encode(weighted_protocol()))
    assert fit["validation"]["calls"]["required"] == 564
    for arm, upper in (("full", 6), ("selective", 0)):
        last = fit["arms"][arm]["epochs"][-1]
        assert last["required_token_errors_upper_bound"] == upper
        assert last["required_exact_calls_lower_bound"] == 564 - upper
        assert last["turns"] == routes[arm + "_turns"]
        assert last["update"] == fit["arms"][arm]["primary_update"] == 238
    assert risk["eligible_tasks"] == 349 and risk["prompts_per_model"] == 3490
    assert risk["protocol_sha256"] == digest(
        encode({k: v for k, v in risk.items() if k != "protocol_sha256"})
    )
    assert (
        risk["protocol_sha256"]
        == "07cd2fddc0dd5d7a3b148afdd291891e117cf07064b8d0c388f112b4fdeb1878"
    )
    assert report["probes"]["paired"] is False
    for private in ("token_ids", "task_id", "input_ids", "messages", "adapter_model", "/Users/"):
        assert private not in json.dumps(report)
