"""Score the emitted tokens of one turn and accumulate a fixed-denominator GRPO loss."""

import math
from inspect import signature
from typing import TYPE_CHECKING

from .grpo_protocol import GRPO
from .qwen_tokens import CONTEXT

if TYPE_CHECKING:
    from .grpo_rollout import Request, Sample


def logprobs(model, request: "Request", sample: "Sample"):
    """Teacher-force the actual response, including EOS, against its original prefix."""
    import torch
    from torch.nn import functional as F

    prefix, response = request.prefix, sample.token_ids
    n = len(response)
    if (
        not prefix
        or not 0 < n <= request.max_tokens <= GRPO.max_tokens
        or n != len(sample.logprobs)
        or len(prefix) + n > CONTEXT
    ):
        raise ValueError("Invalid rollout prefix, response length or budget")
    if GRPO.top_p != 1.0:
        raise ValueError("Scoring requires the unfiltered GRPO sampling distribution")

    # The last prefix position predicts token zero. Never predict an extra token
    # after EOS, or score any tool receipt, earlier action or retry instruction.
    device = next(model.parameters()).device
    ids = torch.tensor([prefix + response[:-1]], dtype=torch.long, device=device)
    target = torch.tensor(response, dtype=torch.long, device=device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    options = (
        {"logits_to_keep": n} if "logits_to_keep" in signature(base.forward).parameters else {}
    )
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **options)
    logits = out.logits[0, -n:].float() / GRPO.temperature
    return -F.cross_entropy(logits, target, reduction="none")


def turn_loss(
    current,
    sample: "Sample",
    advantage: float,
    *,
    episode_tokens: int,
    group_size: int,
    reference=None,
    beta: float = 0.0,
    epsilon: float = 0.2,
):
    """Sum this scalar over every sampled turn in the group before stepping.

    All emitted tokens share a fixed divisor, including EOS and rejected attempts.
    The actual episode length only validates the generation budget.
    Old and reference scores are fixed. Only the current policy receives gradients.
    """
    import torch

    n = len(sample.token_ids)
    if (
        not n
        or current.shape != (n,)
        or not current.is_floating_point()
        or len(sample.logprobs) != n
        or type(episode_tokens) is not int
        or not n <= episode_tokens <= GRPO.max_generation_tokens
        or type(group_size) is not int
        or group_size < 1
    ):
        raise ValueError("Inconsistent GRPO token counts or group size")
    if not math.isfinite(advantage) or not math.isfinite(beta) or beta < 0 or not 0 <= epsilon < 1:
        raise ValueError("Invalid GRPO advantage or coefficient")
    if beta and reference is None:
        raise ValueError("A positive KL coefficient requires reference scores")
    if reference is not None and (
        reference.shape != current.shape or not reference.is_floating_point()
    ):
        raise ValueError("Invalid reference scores")

    current = current.float()
    old = torch.as_tensor(sample.logprobs, device=current.device, dtype=current.dtype).detach()
    scores = [current.detach(), old]
    if reference is not None:
        reference = reference.detach().to(current)
        scores.append(reference)
    values = torch.stack(scores)
    if not (torch.isfinite(values) & (values <= 0)).all():
        raise ValueError("Expected finite nonpositive token log probabilities")

    ratio = (current - old).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    losses = -torch.minimum(ratio * advantage, clipped * advantage)
    if beta:
        delta = reference - current
        losses = losses + beta * (torch.expm1(delta) - delta)
    loss = losses.sum() / (GRPO.max_generation_tokens * group_size)
    if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
        raise ValueError("Non-finite GRPO objective or importance ratio")
    return loss
