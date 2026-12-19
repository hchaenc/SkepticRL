"""Week 5 identity checks with CPU fixtures. No real model or benchmark files."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from skepticrl.models import final_hf as final
from skepticrl.models.base import BackendError


def _pin(arm, path, monkeypatch):
    files = final._digests(path, final.sft_service.FILES)
    fields = {key: files[name] for name, key in final.sft_service.FILES.items()}
    monkeypatch.setitem(final._FILES, arm, fields)


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    full = tmp_path / "train/full/step-000238/adapter"
    paired = tmp_path / "paired"
    recipe = {"r": 16, "lora_alpha": 32, "target_modules": ["v_proj", "q_proj"]}
    for name, folder in (("full", full), (final.PAIRED, paired)):
        folder.mkdir(parents=True)
        if folder == paired:
            recipe.update(
                peft_version="0.22.0",
                ensure_weight_tying=False,
                arrow_config=None,
                target_modules=["q_proj", "v_proj"],
            )
        (folder / "adapter_config.json").write_text(json.dumps(recipe))
        (folder / "adapter_model.safetensors").write_bytes(name.encode())
        _pin(name, folder, monkeypatch)
    monkeypatch.setattr(final.compact, "_handoff", lambda _: deepcopy(final._FILES))
    return tmp_path, paired


@pytest.mark.parametrize("filename", list(final.sft_service.FILES))
def test_both_paired_files_pinned(handoff, filename):
    bundle, paired = handoff
    expected = final.model_plan()
    assert final.verify_bundle(bundle, paired) == expected
    assert (
        expected["paired_serving_config_sha256"]
        == expected["adapters"]["full"]["adapter_config_sha256"]
    )
    (paired / filename).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="paired step-3 files"):
        final.verify_bundle(bundle, paired)


@pytest.mark.parametrize(
    "change", [{"lora_alpha": 8}, {"arrow_config": {}}, {"ensure_weight_tying": True}]
)
def test_compatibility_rejects_new_active_options_even_if_rehashed(handoff, monkeypatch, change):
    bundle, paired = handoff
    path = paired / "adapter_config.json"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), **change}))
    _pin(final.PAIRED, paired, monkeypatch)
    with pytest.raises(ValueError, match="LoRA recipe"):
        final.verify_bundle(bundle, paired)


@pytest.mark.parametrize("corrupt", [False, True])
def test_sequential_tiny_qwen_and_staging(handoff, monkeypatch, corrupt):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    bundle, paired = handoff
    model = Qwen3ForCausalLM(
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
    for i, arm in enumerate(final.ARMS[1:], 1):
        folder = paired if arm == final.PAIRED else bundle / f"train/{arm}/step-000238/adapter"
        adapter = peft.get_peft_model(
            deepcopy(model),
            peft.LoraConfig(r=16, lora_alpha=32, target_modules=["v_proj"], task_type="CAUSAL_LM"),
        )
        with torch.no_grad():
            for tensor in adapter.parameters():
                if tensor.requires_grad:
                    tensor.fill_(i / 8)
        adapter.save_pretrained(folder, save_embedding_layers=False)
        if arm == final.PAIRED:
            config = folder / "adapter_config.json"
            additions = {
                "peft_version": "0.22.0",
                "ensure_weight_tying": False,
                "arrow_config": None,
            }
            config.write_text(json.dumps({**json.loads(config.read_bytes()), **additions}))
        _pin(arm, folder, monkeypatch)

    def cpu_session(self, plan, train):
        self.arm, self.model = "base", model
        self._staged = TemporaryDirectory()
        for name in final.sft_service.ARMS:
            folder = Path(self._staged.name) / name
            folder.mkdir()
            for filename in final.sft_service.FILES:
                src = train / name / "step-000238/adapter" / filename
                (folder / filename).write_bytes(src.read_bytes())

    monkeypatch.setattr(final.hf_behavior.HFSession, "__init__", cpu_session)
    monkeypatch.setattr(final, "_DEVICE", "cpu")
    from safetensors.torch import load_file

    from skepticrl.training.grpo_pilot import tensor_digest

    with pytest.raises(ValueError, match="reloaded Week 4C"):
        final.Session(bundle, paired)
    monkeypatch.setattr(
        final, "PAIRED_TENSORS", tensor_digest(load_file(str(paired / "adapter_model.safetensors")))
    )
    session = final.Session(bundle, paired)
    with pytest.raises(ValueError, match="order"):
        session.backend("selective")
    previous = session.backend("base")
    original = (paired / "adapter_config.json").read_bytes()
    for arm in ("full", "selective", "paired_step_3"):
        if arm == final.PAIRED and corrupt:
            (paired / "adapter_model.safetensors").write_bytes(b"changed")
            with pytest.raises(ValueError, match="changed before loading"):
                session.backend(arm)
            with pytest.raises(BackendError, match="Stale"):
                previous.generate([], [], max_tokens=2, seed=42)
            return
        current = session.backend(arm)
        assert current.session.model.active_adapters == [arm]
        assert not any(p.requires_grad for p in session.model.parameters())
        assert current.temperature == 0 and current.top_p == 1.0
        with pytest.raises(BackendError, match="Stale"):
            previous.generate([], [], max_tokens=2, seed=42)
        previous = current
    with pytest.raises(ValueError, match="order"):
        session.backend("paired_step_3")
    assert (paired / "adapter_config.json").read_bytes() == original
