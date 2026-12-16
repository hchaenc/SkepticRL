"""Offline gradient checks for per-turn training. No model download."""

import math

import pytest

from skepticrl.training.grpo_loss import logprobs, turn_loss
from skepticrl.training.grpo_protocol import GRPO
from skepticrl.training.grpo_rollout import Request, Sample

torch = pytest.importorskip("torch")


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rows = torch.nn.Parameter(torch.eye(7))

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep=0):
        self.inputs = input_ids.tolist()
        self.kept = logits_to_keep
        assert not use_cache and attention_mask.all()
        return type("Output", (), {"logits": self.rows[input_ids[:, -logits_to_keep:]]})


def test_only_emitted_tokens_score_with_real_prefix_and_temperature():
    policy = TinyPolicy()
    req = Request(prefix=(1, 2, 3), max_tokens=3, seed=17)
    # The last token stands for EOS in this seven-token vocabulary.
    sample = Sample(token_ids=(4, 5, 6), logprobs=(-2.0,) * 3)
    scores = logprobs(policy, req, sample)
    assert policy.inputs == [[1, 2, 3, 4, 5]]
    assert policy.kept == 3
    rows = torch.log_softmax(policy.rows.detach() / GRPO.temperature, dim=-1)
    torch.testing.assert_close(scores, rows[[3, 4, 5], [4, 5, 6]])
    scores.sum().backward()
    active = policy.rows.grad.abs().sum(1).nonzero().flatten()
    assert active.tolist() == [3, 4, 5]
    assert policy.rows.grad[5, 6] > 0


@pytest.mark.parametrize(
    "advantage,effective,gradient",
    [(2, [1.2, 0.6, 1.0], [0, -1.2, -2]), (-2, [1.7, 0.8, 1.0], [3.4, 0, 2])],
)
def test_clipping_applies_in_the_right_direction(advantage, effective, gradient):
    sample = Sample(token_ids=(4, 5, 6), logprobs=(-2.0,) * 3)
    current = (torch.tensor([1.7, 0.6, 1.0]).log() - 2).requires_grad_()
    loss = turn_loss(current, sample, advantage, episode_tokens=3, group_size=8)
    assert loss.item() == pytest.approx(
        -advantage * sum(effective) / (8 * GRPO.max_generation_tokens)
    )
    loss.backward()
    torch.testing.assert_close(
        current.grad, torch.tensor(gradient) / (8 * GRPO.max_generation_tokens)
    )


def test_per_token_gradient_is_independent_of_episode_length_and_turn_count():
    total = 0
    for lengths in ((1,), (2, 3, 1)):
        for n in lengths:
            sample = Sample(token_ids=(4,) * n, logprobs=(-2.0,) * n)
            current = torch.full((n,), -2.0, requires_grad=True)
            loss = turn_loss(current, sample, 1.0, episode_tokens=sum(lengths), group_size=2)
            total += loss.item()
            loss.backward()
            torch.testing.assert_close(
                current.grad, torch.full((n,), -0.5 / GRPO.max_generation_tokens)
            )
    assert total == pytest.approx(-7 / (2 * GRPO.max_generation_tokens))


def test_reference_kl_matches_sampled_estimator_and_is_detached():
    sample = Sample(token_ids=(4,), logprobs=(-1.0,))
    current = torch.tensor([-1.0], requires_grad=True)
    ref = torch.tensor([-2.0], requires_grad=True)
    loss = turn_loss(current, sample, 0.0, episode_tokens=1, group_size=8, reference=ref, beta=0.2)
    assert loss.item() == pytest.approx(0.2 * math.exp(-1) / (8 * GRPO.max_generation_tokens))
    loss.backward()
    assert current.grad.item() == pytest.approx(
        0.2 * (1 - math.exp(-1)) / (8 * GRPO.max_generation_tokens)
    )
    assert ref.grad is None


@pytest.mark.parametrize(
    "args",
    [
        {"episode_tokens": 0},
        {"episode_tokens": GRPO.max_generation_tokens + 1},
        {"group_size": 0},
        {"beta": 0.2},
        {"beta": -0.1},
        {"epsilon": -0.1},
        {"reference": torch.zeros(2)},
        {"current": torch.tensor([float("nan")])},
        {"current": torch.tensor([0.1])},
        {"advantage": float("inf")},
    ],
)
def test_rejects_invalid_scores_counts_and_coefficients(args):
    sample = Sample(token_ids=(4,), logprobs=(-1.0,))
    base = {"current": torch.tensor([-1.0]), "advantage": 1.0, "episode_tokens": 1, "group_size": 8}
    with pytest.raises(ValueError):
        turn_loss(sample=sample, **{**base, **args})
