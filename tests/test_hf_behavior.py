"""Offline checks for the HF control, including raw replay and tiny CPU PEFT models."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from skepticrl import make
from skepticrl.agents.loop import _parse, run_agent
from skepticrl.agents.schemas import tools_for
from skepticrl.models import hf_behavior as hf
from skepticrl.models.base import BackendError


def _call(name="get_metadata", **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


class Tokenizer:
    pad_token_id = 0
    text = _call()

    def __len__(self):
        return hf.EOS + 1

    def apply_chat_template(self, history, **options):
        assert options == {
            "tools": [],
            "add_generation_prompt": True,
            "tokenize": False,
            "enable_thinking": False,
        }
        self.history = history
        return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, prompt, *, add_special_tokens):
        assert not add_special_tokens
        return [1, 2]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert hf.EOS not in ids
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return self.text if ids else ""


def test_replay_eos_truncation_and_history():
    tokenizer = Tokenizer()
    reply = hf.decode_completion(tokenizer, [5, hf.EOS], 33, 2)
    assert (reply.prompt_tokens, reply.completion_tokens, reply.finish_reason) == (
        33,
        2,
        "tool_calls",
    )
    assert _parse(reply.message, reply.finish_reason, "count", "clarified") == {
        "name": "get_metadata",
        "arguments": {},
    }
    history = [reply.message, {"role": "tool", "content": "{}"}]
    assert hf.prompt_ids(tokenizer, history, []) == [1, 2]
    assert tokenizer.history[0]["tool_calls"][0]["function"]["arguments"] == {}
    assert reply.message["tool_calls"][0]["function"]["arguments"] == "{}"
    incomplete = hf.decode_completion(tokenizer, [5], 33, 1)
    assert incomplete.finish_reason == "length"
    with pytest.raises(ValueError, match="Incomplete"):
        _parse(incomplete.message, incomplete.finish_reason, "count", "clarified")
    empty = hf.decode_completion(tokenizer, [hf.EOS], 33, 1)
    assert empty.finish_reason == "stop" and empty.message["content"] == ""


@pytest.mark.parametrize(
    "text",
    [
        "I cannot do this.",
        _call() + _call(),
        _call() + "<tool_call>",
        _call("unknown"),
        "<tool_call>{</tool_call>",
        '<tool_call>{"name":"get_metadata","arguments":{},"arguments":{}}</tool_call>',
        '<tool_call>{"name":"get_metadata","arguments":{"source":NaN}}</tool_call>',
    ],
)
def test_format_errors_go_to_loop(text):
    tokenizer = Tokenizer()
    tokenizer.text = text
    reply = hf.decode_completion(tokenizer, [6, hf.EOS], 10, 3)
    with pytest.raises(ValueError):
        _parse(reply.message, reply.finish_reason, "count", "clarified")


@pytest.mark.parametrize(
    "ids", [[], [True], [0], [hf.EOS, hf.EOS], [-1, hf.EOS], [hf.EOS + 1, hf.EOS], [4, 5, hf.EOS]]
)
def test_replay_rejects_invalid_tokens_and_lengths(ids):
    with pytest.raises(ValueError):
        hf.decode_completion(Tokenizer(), ids, 33, 2)


def test_shard_hashes_use_bytes_not_cache_names(tmp_path, monkeypatch):
    blob = tmp_path / "xet-object"
    blob.write_bytes(b"checkpoint")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"key": "shard"}})
    )
    (tmp_path / "shard").symlink_to(blob)
    monkeypatch.setattr(hf, "SHARDS", {"shard": sha256(b"checkpoint").hexdigest()})
    assert hf._verify_shards(tmp_path) == hf.SHARDS
    blob.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        hf._verify_shards(tmp_path)


def test_real_chat_replay_retries_and_budget():
    if not hf.TOKENIZER_DIR.is_dir():
        pytest.skip("Pinned tokenizer assets not staged")
    pytest.importorskip("transformers")
    tokenizer = hf.load_tokenizer(hf.TOKENIZER_DIR)
    env = make(fault="clean", visible=100, op="count")
    answers = iter(
        [
            "no call",
            _call("query_orders", filters=env.reset()["filters"]),
            _call("compute", op="count", handle="h1"),
            _call("submit_answer", value=100, evidence_handle="h2"),
        ]
    )
    seen = []

    class Replay:
        def generate(self, messages, tools, *, max_tokens, seed):
            assert tools == tools_for("clarified")
            prefix = hf.prompt_ids(tokenizer, messages, tools)
            seen.append(tokenizer.decode(prefix))
            ids = tokenizer.encode(next(answers), add_special_tokens=False) + [hf.EOS]
            return hf.decode_completion(tokenizer, ids, len(prefix), max_tokens)

    result = run_agent(
        env, Replay(), "standard", seed=31, guidance="pagination", tool_version="clarified"
    )
    assert result["format_errors"] == result["format_retries"] == 1
    assert result["format_recovered"] and result["final"]["info"]["success"]
    assert "Invalid format" in seen[1]
    assert '"arguments": {"filters":' in seen[2]
    assert str(4096 - sum(t["completion_tokens"] for t in result["turns"][:2])) in seen[2]


def test_sequential_peft_and_sampling_on_tiny_cpu_model(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    monkeypatch.setattr(hf, "EOS", 31)
    session = object.__new__(hf.HFSession)
    session.model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=128,
            eos_token_id=31,
            pad_token_id=0,
            bos_token_id=1,
        )
    ).eval()
    session.model.generation_config.top_k = 1
    original_generate = session.model.generate
    configs = []

    def inspect_generation(**kwargs):
        assert kwargs["use_model_defaults"] is False
        configs.append(kwargs["generation_config"])
        return original_generate(**kwargs)

    monkeypatch.setattr(session.model, "generate", inspect_generation)
    session.arm = "base"
    session.tokenizer = Tokenizer()
    session._staged = TemporaryDirectory(dir=tmp_path)
    for arm in ("full", "selective"):
        adapter = peft.get_peft_model(
            deepcopy(session.model),
            peft.LoraConfig(
                r=2,
                target_modules=["v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        with torch.no_grad():
            for name, parameter in adapter.named_parameters():
                if "lora_B" in name:
                    parameter.normal_()
        adapter.save_pretrained(Path(session._staged.name) / arm, save_embedding_layers=False)

    with pytest.raises(ValueError, match="order"):
        session.backend("selective", 0)
    with pytest.raises(ValueError, match="sampling"):
        session.backend("base", 0.7, top_p=0.8)
    base = session.backend("base", 0)
    base.generate([], [], max_tokens=3, seed=3)
    greedy = base.last_raw
    base.generate([], [], max_tokens=3, seed=5)
    assert greedy == base.last_raw and not configs[-1].do_sample
    for arm in ("full", "selective"):
        backend = session.backend(arm, 0.7)
        assert session.model.active_adapters == [arm]
        assert not session.model.training
        rng = torch.random.get_rng_state()
        reply = backend.generate([], [], max_tokens=3, seed=31)
        assert torch.equal(torch.random.get_rng_state(), rng)
        cfg = configs[-1]
        assert cfg.do_sample and (cfg.temperature, cfg.top_p, cfg.top_k) == (0.7, 1.0, 0)
        assert cfg.eos_token_id == hf.EOS and cfg.max_new_tokens == 3
        raw = backend.last_raw
        assert reply == hf.decode_completion(session.tokenizer, raw["token_ids"], 2, 3)
        assert raw["text"] == (session.tokenizer.text if raw["token_ids"] != [hf.EOS] else "")
        again = session.backend(arm, 0.7)
        again.generate([], [], max_tokens=3, seed=31)
        assert again.last_raw == raw
    with pytest.raises(BackendError, match="Stale"):
        base.generate([], [], max_tokens=3, seed=3)
    with pytest.raises(ValueError, match="order"):
        session.backend("full", 0)

    session.model.set_adapter("full")
    with pytest.raises(BackendError, match="Stale"):
        again.generate([], [], max_tokens=3, seed=31)
