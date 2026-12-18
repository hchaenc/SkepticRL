"""CPU-only coverage for the pinned continuation parent and replayable gate."""

import json
from pathlib import Path

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import decision_model as dm


@pytest.fixture
def plan():
    path = Path(__file__).resolve().parents[1] / "docs/data/decision-sft-plan.json"
    return json.loads(path.read_bytes())


@pytest.fixture
def inputs(monkeypatch, plan):
    probes = []
    for i in range(16):
        n = 3 if i == 15 else 2
        probes.append(
            {
                "name": f"direct-{i}",
                "positions": list(range(1, n + 1)),
                "scores": {"base": [-5.0] * n, "full": [-0.5] * n, "selective": [-8.0] * n},
            }
        )
    ref = {"runtime": {"gpu": "fixture"}, "probes": probes}
    monkeypatch.setattr(dm.grpo_preflight, "_SCORE_SHA256", digest(encode(ref)))
    runtime = {**plan["stack"], "gpu": "fixture", "uuid": "GPU-fixture"}
    scores = {p["name"]: p["scores"]["full"].copy() for p in probes}
    return runtime, ref, scores


@pytest.mark.parametrize(
    "change", ["weight", "torch", "reference", "gate", "trainable", "score", "privacy", "plan"]
)
def test_offline_gate_recomputed_and_bound(plan, inputs, change):
    proof = json.loads(encode(dm._proof(plan, *inputs)))
    dm.check(plan, proof)
    assert proof["gate"]["positions"] == 33 and proof["gate"]["probe_count"] == 16
    if change == "weight":
        proof["start"]["weights_sha256"] = "other"
    elif change == "torch":
        proof["runtime"]["torch"] = "other"
    elif change == "reference":
        proof["reference"]["probes"][0]["scores"]["full"][0] -= 0.1
    elif change == "gate":
        proof["gate"]["limits"]["rmse"] = 1.0
    elif change == "trainable":
        proof["trainable_parameters"] -= 1
    elif change == "score":
        proof["scores"]["direct-0"][1] -= 0.1
    elif change == "privacy":
        proof["runtime"]["token_ids"] = [1, 2, 3]
    else:
        plan["training"]["learning_rate"] *= 10
    with pytest.raises(ValueError, match="Invalid continuation preflight"):
        dm.check(plan, proof)


def test_recheck_same_policy_in_eval_mode_before_enabling_training(plan, inputs, monkeypatch):
    torch = pytest.importorskip("torch")
    runtime, ref, scores = inputs
    model = torch.nn.Linear(1, 1)
    for p in ref["probes"]:
        p["token_ids"] = [1, 2, 3, 4]
    seen = []

    def score(active, probe):
        assert active is model and not model.training and not torch.is_grad_enabled()
        seen.append(probe["name"])
        return scores[probe["name"]]

    monkeypatch.setattr(dm.hf_behavior, "_runtime", lambda: runtime)
    monkeypatch.setattr(dm.decision_gpu, "reference", lambda bundle: (ref, None))
    monkeypatch.setattr(dm, "_policy", lambda frozen, adapter: model)
    monkeypatch.setattr(dm.probe_reference, "_score", score)
    loaded, proof = dm.load(plan)
    assert loaded is model and loaded.training
    assert len(seen) == 16
    assert "token_ids" not in json.dumps(proof)
    dm.check(plan, proof)
    scores["direct-0"][0] -= 4
    with pytest.raises(ValueError, match="probe"):
        dm.load(plan)
    assert len(seen) == 32 and not model.training


def test_trainable_parent_survives_bf16_and_rejects_file_changes(plan, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    def tiny():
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

    parent = peft.get_peft_model(
        tiny(), peft.LoraConfig(r=2, target_modules=["v_proj"], task_type="CAUSAL_LM")
    )
    with torch.no_grad():
        for param in parent.parameters():
            if param.requires_grad:
                param.fill_(0.1234567)
    parent.save_pretrained(tmp_path, save_embedding_layers=False)
    hashes = dm._digests(tmp_path, dm.sft_service.FILES)
    for name, key in dm.sft_service.FILES.items():
        plan["start"][key] = hashes[name]
    count = sum(p.numel() for p in parent.parameters() if p.requires_grad)
    monkeypatch.setattr(dm, "_TRAINABLE", count)

    def base(model_class, cache_dir, dtype):
        assert dtype == torch.bfloat16
        model = tiny()
        monkeypatch.setattr(model, "to", lambda device: model)
        return model

    monkeypatch.setattr(dm.grpo_preflight, "_load_pinned_base", base)
    loaded = dm._policy(plan, tmp_path)
    assert loaded.is_gradient_checkpointing and not loaded.config.use_cache
    for name, param in loaded.named_parameters():
        assert param.requires_grad == ("lora_" in name)
        if param.requires_grad:
            assert param.dtype == torch.float32 and (param == 0.1234567).all()
    plan["start"]["weights_sha256"] = "changed"
    with pytest.raises(ValueError, match="parent files"):
        dm._policy(plan, tmp_path)
