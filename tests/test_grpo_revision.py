"""Offline tests for the shared Full probe and GRPO base loader."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skepticrl.training import grpo_preflight as gate


@pytest.fixture
def loader(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(eos_token_id=gate.EOS, _attn_implementation="sdpa")
    base = SimpleNamespace(config=config, dtype="bf16")
    cls = Mock()
    cls.from_pretrained.return_value = base
    verify = Mock()
    monkeypatch.setattr(gate.hf_behavior, "_verify_shards", verify)
    return cls, base, verify


@pytest.mark.parametrize("revision", ["absent", None, gate.sft_service.PIN])
def test_offline_pin_and_shards_required_even_without_private_metadata(loader, tmp_path, revision):
    cls, base, verify = loader
    if revision != "absent":
        base.config._commit_hash = revision
    assert gate._load_pinned_base(cls, tmp_path, "bf16") is base
    verify.assert_called_once_with(
        tmp_path / "models--Qwen--Qwen3-4B" / "snapshots" / gate.sft_service.PIN
    )
    cls.from_pretrained.assert_called_once_with(
        gate.sft_service.BASE,
        revision=gate.sft_service.PIN,
        cache_dir=tmp_path,
        dtype="bf16",
        attn_implementation="sdpa",
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("_commit_hash", "other"),
        ("_commit_hash", ""),
        ("eos_token_id", -1),
        ("_attn_implementation", "eager"),
        ("dtype", "fp16"),
    ],
)
def test_wrong_metadata_is_rejected(loader, tmp_path, field, value):
    cls, base, _ = loader
    setattr(base if field == "dtype" else base.config, field, value)
    with pytest.raises(ValueError, match="Unexpected Qwen"):
        gate._load_pinned_base(cls, tmp_path, "bf16")


def test_failed_hash_prevents_loading(loader, tmp_path):
    cls, _, verify = loader
    verify.side_effect = ValueError("shard mismatch")
    with pytest.raises(ValueError, match="shard mismatch"):
        gate._load_pinned_base(cls, tmp_path, "bf16")
    cls.from_pretrained.assert_not_called()
