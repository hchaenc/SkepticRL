"""CPU-only checks of the Full GPU gate and its portable audit record."""

import json
from unittest.mock import Mock

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import grpo_preflight as gate


@pytest.fixture
def fixture(monkeypatch):
    # Small synthetic reference with the production number of scored positions.
    probes = []
    for i in range(16):
        n = 3 if i == 15 else 2
        probes.append(
            {
                "name": "direct-compute" if i == 0 else f"item-{i}",
                "positions": list(range(1, n + 1)),
                "scores": {"base": [-7.0] * n, "full": [-0.5] * n, "selective": [-4.0] * n},
            }
        )
    ref = {"runtime": {"gpu": "fixture"}, "probes": probes}
    monkeypatch.setattr(gate, "_SCORE_SHA256", digest(encode(ref)))
    ref["sha256"] = gate.REFERENCE_SHA256
    for p in probes:
        p["token_ids"] = [42] * 6
    runtime = {
        **gate.TRAINING_VERSIONS,
        "torch": "2.15.0+cu130",
        "cuda": "13.0",
        "gpu": "mock",
        "adapter_dtypes": ["torch.float32"],
    }
    scores = {p["name"]: p["scores"]["full"].copy() for p in probes}
    return ref, runtime, scores


def test_trains_on_exact_model_which_passed_probe(monkeypatch, fixture, tmp_path):
    ref, runtime, scores = fixture
    model, tokenizer = Mock(), object()
    model.train.return_value = model
    measure = Mock(return_value=(model, tokenizer, runtime, scores))
    monkeypatch.setattr(gate, "_reference", lambda bundle, root: ref)
    monkeypatch.setattr(gate, "_measure_full", measure)
    loaded, tok, report = gate.load_verified_full(tmp_path)
    measure.assert_called_once()
    assert measure.call_args.kwargs == {"training": True}
    assert loaded is model and tok is tokenizer
    model.train.assert_called_once()
    assert report["positions"] == 33 and report["probe_count"] == 16
    assert "token_ids" not in json.dumps(report)
    gate.validate_preflight(json.loads(encode(report)))
    # The next call must run its own live check even if a prior report passed.
    scores["item-1"][0] -= 2
    with pytest.raises(ValueError, match="probe mismatch"):
        gate.load_verified_full(tmp_path)
    assert measure.call_count == 2
    model.train.assert_called_once()


@pytest.mark.parametrize("package", list(gate.TRAINING_VERSIONS))
def test_unverified_training_versions_rejected(fixture, package):
    report = gate._training_report(*fixture)
    report["candidate_runtime"][package] = "2.15.0+cpu" if package == "torch" else "unknown"
    with pytest.raises(ValueError, match=package):
        gate.validate_preflight(report)


@pytest.mark.parametrize(
    "field",
    [
        "identity",
        "scores",
        "threshold",
        "reference",
        "runtime",
        "adapter",
        "probability",
        "count",
    ],
)
def test_offline_gate_recomputes_passing_reports(fixture, field):
    report = gate._training_report(*fixture)
    if field == "identity":
        report["identity_ok"] = False
    elif field == "scores":
        report["candidate_scores"]["item-1"][0] -= 0.1
    elif field == "threshold":
        report["limits"]["rmse"] = 0.9
    elif field == "reference":
        report["reference_probes"][1]["scores"]["full"][0] -= 1
    elif field == "runtime":
        report["candidate_runtime"]["cuda"] = None
    elif field == "adapter":
        report["candidate_runtime"]["adapter_dtypes"] = ["torch.bfloat16"]
    elif field == "probability":
        report["forced_tool_name_probability"]["direct-compute"]["delta"] = 0.1
    else:
        report["positions"] = 32
    with pytest.raises(ValueError, match="Invalid Full"):
        gate.validate_preflight(report)


def test_generic_standalone_diagnostic_is_insufficient(fixture):
    with pytest.raises(ValueError):
        gate.validate_preflight(gate._report(*fixture))
