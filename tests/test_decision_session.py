"""The frozen pair and the parent probe are independent gates."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from skepticrl.models.base import BackendError
from skepticrl.training import decision_session as ds


def _pin(folder, arm, monkeypatch):
    hashes = ds._digests(folder, ds.sft_service.FILES)
    fields = {key: hashes[name] for name, key in ds.sft_service.FILES.items()}
    monkeypatch.setitem(ds._FILES, arm, fields)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    for arm in ds.decision_plan.ARMS:
        folder = tmp_path / arm / "step-000048/adapter"
        folder.mkdir(parents=True)
        for filename in ds.sft_service.FILES:
            (folder / filename).write_text(arm + filename)
        _pin(folder, arm, monkeypatch)
    return tmp_path


@pytest.mark.parametrize("filename", ds.sft_service.FILES)
def test_handoff_pins_each_file_to_its_arm(folders, filename):
    pair = ds.handoff(folders)
    assert pair["parent"]["update"] == 238
    assert {k: v["update"] for k, v in pair["arms"].items()} == {
        "continued_full": 48,
        "decision_weighted": 48,
    }
    left, right = (folders / arm / "step-000048/adapter" / filename for arm in pair["arms"])
    right.write_bytes(left.read_bytes())
    with pytest.raises(ValueError, match="checksum mismatch for decision_weighted"):
        ds.handoff(folders)


def _parent(monkeypatch):
    probes = [
        {
            "name": "a",
            "positions": [1],
            "scores": {"base": [-4.0], "full": [-0.5], "selective": [-3.0]},
        }
    ]
    monkeypatch.setattr(ds.decision_gpu, "reference", lambda root: ({"probes": probes}, None))
    return {**ds.hf_behavior.STACK, "gpu": "fixture", "uuid": "GPU-fixture"}, {"a": [-0.5]}


def test_replay_binds_pair_and_recomputes_gate(folders, monkeypatch):
    runtime, scores = _parent(monkeypatch)
    proof = {
        "schema": "decision-eval-hf-v1",
        "handoff": ds.handoff(folders),
        "runtime": runtime,
        "reference_sha256": ds.grpo_preflight.REFERENCE_SHA256,
        "shards": ds.hf_behavior.SHARDS,
        "scores": scores,
    }
    assert ds.check_proof(proof)["passed"]
    for path, change in [
        (("runtime", "torch"), "other"),
        (("handoff", "parent", "update"), 237),
        (("handoff", "arms", "decision_weighted", "weights_sha256"), "other"),
        (("scores", "a"), [-4.0]),
        (("shards",), {}),
        (("reference_sha256",), "other"),
        (("extra",), []),
    ]:
        bad = deepcopy(proof)
        obj = bad
        for field in path[:-1]:
            obj = obj[field]
        obj[path[-1]] = change
        with pytest.raises(ValueError, match="Invalid decision evaluation proof"):
            ds.check_proof(bad)


def test_switch_real_tiny_peft_and_reject_stale_backends(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    runtime, scores = _parent(monkeypatch)
    base = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    ).eval()
    for i, arm in enumerate(("full", *ds.decision_plan.ARMS)):
        folder = tmp_path / arm / "step-000048/adapter"
        tiny = peft.get_peft_model(
            deepcopy(base),
            peft.LoraConfig(r=16, target_modules=["v_proj"], task_type="CAUSAL_LM"),
        )
        with torch.no_grad():
            for param in tiny.parameters():
                if param.requires_grad:
                    param.fill_(0.1 * (i + 1))
        tiny.save_pretrained(folder, save_embedding_layers=False)
        if arm != "full":
            _pin(folder, arm, monkeypatch)
    monkeypatch.setattr(ds, "_DEVICE", "cpu")
    token = object()

    def parent(bundle):
        assert torch.is_inference_mode_enabled()
        model = ds.hf_behavior._attach(base, "full", tmp_path / "full/step-000048/adapter")
        session = SimpleNamespace(model=model, tokenizer=token)
        return SimpleNamespace(session=session), runtime, scores

    monkeypatch.setattr(ds.decision_gpu, "_session", parent)
    session = ds.Session(tmp_path)
    assert ds.check_proof(session.proof)["passed"] and session.tokenizer is token
    with pytest.raises(ValueError, match="continuation"):
        session.backend("full")
    first = session.backend("continued_full")
    assert first.temperature == 0 and first.top_p == 1.0
    assert session.model.active_adapters == [first.arm] and not session.model.training
    assert not any(param.requires_grad for param in session.model.parameters())
    second = session.backend("decision_weighted")
    assert session.model.active_adapters == [second.arm]
    with pytest.raises(BackendError, match="Stale"):
        first.generate([], [], max_tokens=2, seed=42)
    with (
        torch.inference_mode(),
        session.model.disable_adapter(),
        pytest.raises(ValueError, match="active unmerged"),
    ):
        session.backend("continued_full")
    with pytest.raises(BackendError, match="Stale"):
        second.generate([], [], max_tokens=2, seed=42)
