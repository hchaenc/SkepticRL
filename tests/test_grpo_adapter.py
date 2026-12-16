"""Offline Full gate tests. No model, tokenizer files or optional runtime required."""

import json
import math
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from skepticrl.agents import adapter_probe, sft_service
from skepticrl.benchmark.store import digest, encode
from skepticrl.training import probe_reference

spec = spec_from_file_location(
    "check_grpo_adapter", Path(__file__).resolve().parents[1] / "scripts" / "check_grpo_adapter.py"
)
gate = module_from_spec(spec)
spec.loader.exec_module(gate)


@pytest.fixture
def case(monkeypatch):
    probes = []
    for i in range(16):
        length = 2 if i < 15 else 3
        probes.append(
            {
                "name": ["direct-count_orders", "verify-count_orders"][i] if i < 2 else f"item-{i}",
                "token_ids": list(range(length + 1)),
                "positions": list(range(1, length + 1)),
                "scores": {
                    "base": [-7.0] * length,
                    "full": [-0.5] * length,
                    "selective": [-4.0] * length,
                },
            }
        )
    monkeypatch.setattr(probe_reference, "PROBES_SHA256", probe_reference._probe_hash(probes))
    runtime = dict.fromkeys(("torch", "transformers", "peft", "gpu", "cuda"), "saved")
    ref = probe_reference._record({}, probes, runtime)
    return ref, {p["name"]: list(p["scores"]["full"]) for p in probes}


@pytest.mark.parametrize("drift", [0.0, 2.0])
def test_full_gate_uses_all_positions_and_reports_count_shift(monkeypatch, case, capsys, drift):
    ref, samples = case
    samples["verify-count_orders"][0] -= drift
    monkeypatch.setattr(gate, "_reference", lambda bundle, root: ref)
    monkeypatch.setattr(gate, "_measure", lambda ref, root: ({"trl": "candidate"}, samples))
    assert gate.main([]) == (1 if drift else 0)
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "grpo-full-preflight-v1"
    assert report["positions"] == 33 and report["probe_count"] == 16
    assert report["candidate_runtime"] == {"trl": "candidate"}
    assert report["limits"] == adapter_probe._LIMITS
    assert report["passed"] == report["numerical_ok"] == (drift == 0)
    assert report["identity_ok"]
    assert report["rmse"]["full"] == pytest.approx(drift / math.sqrt(33))
    assert report["max_absolute"] == drift
    d = report["forced_tool_name_probability"]["verify-count_orders"]
    assert d["reference"] == pytest.approx(math.exp(-1))
    assert d["observed"] == pytest.approx(math.exp(-1 - drift))
    assert "observed" not in report and "proof" not in report


def test_ambiguous_adapter_stops_even_when_numerically_close(case):
    ref, samples = case
    for p in ref["probes"]:
        p["scores"]["selective"] = p["scores"]["full"]
    result = gate._compare(ref["probes"], samples)
    assert result["numerical_ok"] and not result["identity_ok"] and not result["passed"]


@pytest.mark.parametrize("sample", [[], [-0.1, float("nan")], [-1.0, 0.01]])
def test_malformed_scores(case, sample):
    ref, samples = case
    samples["verify-count_orders"] = sample
    with pytest.raises(ValueError, match="log probabilities"):
        gate._compare(ref["probes"], samples)


def test_self_consistent_replacement_reference_rejected_before_gpu(case, tmp_path, monkeypatch):
    ref, _ = case
    (tmp_path / "plan.json").write_bytes(encode({}))
    (tmp_path / "reference.json").write_bytes(encode(ref))
    monkeypatch.setattr(sft_service, "_check_plan", lambda plan: None)
    monkeypatch.setattr(gate, "MODEL_PLAN", digest(encode({})))
    monkeypatch.setattr(gate, "_measure", lambda *a: pytest.fail("GPU must remain idle"))
    with pytest.raises(ValueError, match="original A40"):
        gate.main(["--bundle", str(tmp_path)])


def test_fp32_starting_weights_survive_bf16_base_and_reload(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from skepticrl.training.grpo_adapter import attach_starting_adapter

    def base():
        return Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            )
        ).to(torch.bfloat16)

    model = peft.get_peft_model(
        base(), peft.LoraConfig(r=2, target_modules=["v_proj"], task_type="CAUSAL_LM")
    )
    with torch.no_grad():
        for v in model.parameters():
            if v.requires_grad:
                v.fill_(0.1234567)
    model.save_pretrained(tmp_path, save_embedding_layers=False)
    loaded = attach_starting_adapter(base(), tmp_path)
    weights = [v for v in loaded.parameters() if v.requires_grad]
    assert len(weights) == 2
    assert all(v.dtype == torch.float32 and (v == 0.1234567).all() for v in weights)
    path = tmp_path / "adapter_model.safetensors"
    corrupted = load_file(str(path))
    corrupted.pop(next(iter(corrupted)))
    save_file(corrupted, str(path))
    with pytest.raises(ValueError, match="starting adapter"):
        attach_starting_adapter(base(), tmp_path)
