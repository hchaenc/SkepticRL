"""Offline checks of GRPO token sampling with tiny, random LoRA weights."""

from types import SimpleNamespace

import pytest

from skepticrl.training.grpo_loss import logprobs
from skepticrl.training.grpo_protocol import GRPO
from skepticrl.training.grpo_rollout import Request
from skepticrl.training.grpo_sampler import HFSampler
from skepticrl.training.qwen_tokens import CONTEXT

TOKENIZER = SimpleNamespace(pad_token_id=0, eos_token_id=31)


def _request(prefix, limit, seed):
    return Request(prefix=tuple(prefix), max_tokens=limit, seed=seed)


@pytest.fixture
def model():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9)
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
                eos_token_id=TOKENIZER.eos_token_id,
                pad_token_id=TOKENIZER.pad_token_id,
                bos_token_id=1,
                attn_implementation="sdpa",
            )
        )
        base.config.use_cache = False
        base.generation_config.top_k = 1
        adapter = peft.get_peft_model(
            base,
            peft.LoraConfig(
                r=2,
                target_modules=["v_proj"],
                lora_dropout=0.3,
                task_type="CAUSAL_LM",
            ),
        )
        with torch.no_grad():
            for name, param in adapter.named_parameters():
                if "lora_B" in name:
                    param.normal_(0, 0.1)
        return adapter.train()


def test_sampler_logprobs_match_unpadded_teacher_forcing(model):
    import torch

    sample = HFSampler(model, TOKENIZER)
    requests = [_request([3, 4, 5, 6], 2, 9), _request([7, 8], 5, 122), _request([7, 8], 5, 93)]
    rng = torch.random.get_rng_state()
    batch = sample(requests)
    assert model.training and torch.equal(rng, torch.random.get_rng_state())
    assert batch == sample(requests)
    assert batch[1].token_ids != batch[2].token_ids
    model.eval()
    for req, got in zip(requests, batch, strict=True):
        assert got.token_ids == sample([req])[0].token_ids
        assert len(got.token_ids) == len(got.logprobs)
        prefix = len(req.prefix)
        with torch.no_grad():
            ids = torch.tensor([req.prefix + got.token_ids[:-1]])
            logits = model(input_ids=ids, use_cache=False).logits[0, prefix - 1 :]
            scores = (logits.float() / GRPO.temperature).log_softmax(-1)
            expected = scores.gather(1, torch.tensor(got.token_ids)[:, None])[:, 0]
        assert got.logprobs == pytest.approx(expected.tolist(), abs=1e-5)
        assert logprobs(model, req, got).tolist() == pytest.approx(got.logprobs, abs=1e-5)
    assert not model.training


def test_sampler_eos_and_per_row_limits_shrink_cache(model):
    import torch

    seen = []

    def control(module, args, kwargs, output):
        assert not torch.is_grad_enabled() and not module.training
        assert kwargs["logits_to_keep"] == 1 and kwargs["use_cache"]
        assert (kwargs.get("cache", kwargs.get("past_key_values")) is None) == (not seen)
        seen.append((kwargs["attention_mask"].tolist(), kwargs["position_ids"].tolist()))
        logits = output.logits
        assert logits.shape[1] == 1
        logits.fill_(-torch.inf)
        logits[:, :, 4] = 0
        if len(seen) == 1:
            logits[1, :, 4] = -torch.inf
            logits[1, :, TOKENIZER.eos_token_id] = 0

    hook = model.register_forward_hook(control, with_kwargs=True)
    try:
        batch = HFSampler(model, TOKENIZER)(
            [_request([4, 3, 2], 2, 9), _request([6, 5], 3, 8), _request([0], 3, 7)]
        )
    finally:
        hook.remove()
    assert [s.token_ids for s in batch] == [(4, 4), (31,), (4, 4, 4)]
    assert [s.logprobs for s in batch] == [(0, 0), (0,), (0, 0, 0)]
    assert seen == [
        ([[1, 1, 1], [0, 1, 1], [0, 0, 1]], [[0, 1, 2], [0, 0, 1], [0, 0, 0]]),
        ([[1, 1, 1, 1], [0, 0, 1, 1]], [[3], [1]]),
        ([[0, 0, 1, 1, 1]], [[2]]),
    ]
    assert model.training


def test_sampler_rejects_nonfinite_and_restores_mode(model):
    def corrupt(module, args, output):
        output.logits.fill_(float("nan"))

    with model.register_forward_hook(corrupt), pytest.raises(ValueError, match="Non-finite"):
        HFSampler(model, TOKENIZER)([_request([5], 1, 7)])
    assert model.training


def test_empty_and_invalid_requests_do_not_call_model():
    sample = HFSampler(None, TOKENIZER)
    assert sample([]) == []
    for prefix, limit, seed in [([], 1, 1), ([1], 0, 1), ([1] * CONTEXT, 1, 1), ([1], 1, -2)]:
        with pytest.raises(ValueError):
            sample([_request(prefix, limit, seed)])


def test_greedy_control_uses_exact_argmax_without_sampling_noise(model):
    import torch

    sampler = HFSampler(model, TOKENIZER)
    a, b = sampler([_request([4, 5, 6], 4, 0), _request([4, 5, 6], 4, 99)], greedy=True)
    assert a == b
    assert model.training
    model.eval()
    ids = [4, 5, 6]
    with torch.no_grad():
        for token in a.token_ids:
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
            assert token == int(logits.argmax())
            ids.append(token)
