"""No GPU, serving process, credentials or model downloads required."""

import argparse
import json
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training import probe_reference as ref


def _inputs():
    return [{"name": "fixture", "token_ids": [2, 3, 5, 7, 11], "positions": [2, 4]}]


@pytest.fixture
def example(monkeypatch):
    probes = _inputs()
    monkeypatch.setattr(ref, "PROBES_SHA256", ref._probe_hash(probes))
    probes[0]["scores"] = {"base": [-0.1, -0.2], "full": [-2.0, 0], "selective": [0, -3.0]}
    runtime = {
        "torch": "2.8.0",
        "transformers": "4.57.3",
        "peft": "0.17.1",
        "gpu": "test",
        "cuda": "test",
    }
    plan = {"full": {"adapter_sha256": "a" * 64}, "selective": {"adapter_sha256": "b" * 64}}
    return ref._record(plan, probes, runtime), {"base": SimpleNamespace(sft_launch={"plan": plan})}


def test_replay_reference_matches_only_one_plan(example, tmp_path):
    record, configs = example
    path = tmp_path / "ref.json"
    path.write_bytes(encode(record))
    assert ref.read_reference(path, configs) == record
    configs["base"].sft_launch["plan"]["full"]["adapter_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="reference"):
        ref.read_reference(path, configs)


@pytest.mark.parametrize(
    "damage", ("missing_score", "logprob", "tokens", "revision", "checksum", "extra")
)
def test_tampering_stops_before_inference(example, damage):
    data, configs = example
    if damage == "missing_score":
        data["probes"][0]["scores"]["full"].pop()
    elif damage == "logprob":
        data["probes"][0]["scores"]["base"][0] = 0.1
    elif damage == "tokens":
        data["probes"][0]["token_ids"][1] += 1
    elif damage == "revision":
        data["revision"] = "d" * 40
    elif damage == "extra":
        data["probes"][0]["scores"]["pilot"] = [-1, -1]
    if damage == "checksum":
        data["sha256"] = "e" * 64
    else:
        data.pop("sha256")
        data["sha256"] = digest(encode(data))
    with pytest.raises(ValueError, match="reference"):
        ref.validate_reference(data, configs)


def test_cli_checks_final_adapters_and_refuses_overwrite(tmp_path, monkeypatch):
    from skepticrl.agents import sft_eval

    parser = argparse.ArgumentParser()
    ref.add_reference_command(parser.add_subparsers())
    path = tmp_path / "reference.json"
    args = parser.parse_args(
        ["sft-probe-reference", "--checkpoints", str(tmp_path), "--out", str(path)]
    )

    def rejected(backend, checkpoints):
        assert backend == "vllm" and checkpoints == tmp_path
        raise ValueError("mismatched plans")

    monkeypatch.setattr(sft_eval, "evaluation_plan", rejected)
    monkeypatch.setattr(ref, "_generate", lambda *args: pytest.fail("GPU should stay idle"))
    with pytest.raises(ValueError, match="mismatched"):
        ref.reference_command(args)
    assert not path.exists()
    path.write_text("{}")
    with pytest.raises(ValueError, match="new reference"):
        ref.reference_command(args)
    assert json.loads(path.read_bytes()) == {}


def test_frozen_probe_tokens_if_local():
    if not ref.TOKENIZER_DIR.is_dir() or not find_spec("transformers"):
        pytest.skip("Optional local tokenizer assets")
    probes = ref._inputs(ref.load_tokenizer(ref.TOKENIZER_DIR))
    assert ref._probe_hash(probes) == ref.PROBES_SHA256
    assert len(probes) == 16
    assert sum(len(p["positions"]) for p in probes) == 33


def test_real_tiny_qwen_scores_match_full_logits_for_each_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    probes = _inputs()
    ids = torch.tensor([probes[0]["token_ids"]])

    def expected(model):
        with torch.inference_mode():
            logits = model.eval()(ids, use_cache=False).logits[0].log_softmax(-1)
        return [logits[i - 1, ids[0, i]].item() for i in probes[0]["positions"]]

    torch.manual_seed(17)
    base = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=128,
        )
    )
    truth = {"base": expected(base)}
    for arm in ref.ARMS:
        config = peft.LoraConfig(r=2, target_modules=["v_proj"], task_type="CAUSAL_LM")
        model = peft.get_peft_model(deepcopy(base), config)
        with torch.no_grad():
            for key, p in model.named_parameters():
                if "lora_B" in key:
                    p.normal_()
        truth[arm] = expected(model)
        model.save_pretrained(tmp_path / arm, save_embedding_layers=False)
    assert truth["full"] != truth["selective"] != truth["base"]
    ref._score_all(base, tmp_path, probes)
    for arm, scores in truth.items():
        assert probes[0]["scores"][arm] == pytest.approx(scores, abs=1e-5)
