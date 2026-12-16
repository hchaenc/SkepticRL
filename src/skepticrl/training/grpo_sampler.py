"""Batched sampling of one action per live GRPO environment, with exact token scores."""

import math

from .grpo_protocol import GRPO
from .grpo_rollout import Request, Sample
from .qwen_tokens import CONTEXT, EOS


class HFSampler:
    """Single-device Qwen3 sampler. Caches and random streams belong to one turn."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.pad = tokenizer.pad_token_id
        self.eos = getattr(tokenizer, "eos_token_id", EOS)
        if any(type(i) is not int or i < 0 for i in (self.pad, self.eos)):
            raise ValueError("Missing valid padding or EOS token")
        if GRPO.top_p != 1.0 or GRPO.temperature <= 0:
            raise ValueError("Expected unfiltered GRPO sampling with positive temperature")

    def __call__(self, requests: list[Request], *, greedy=False) -> list[Sample]:
        if not requests:
            return []
        for req in requests:
            if (
                not req.prefix
                or type(req.max_tokens) is not int
                or not 0 < req.max_tokens <= GRPO.max_tokens
                or len(req.prefix) + req.max_tokens > CONTEXT
                or type(req.seed) is not int
                or not 0 <= req.seed < 2**64
            ):
                raise ValueError("Invalid GRPO prefix, turn allowance or seed")

        import torch

        training = self.model.training
        try:
            self.model.eval()
            with torch.inference_mode():
                return self._decode(requests, greedy)
        finally:
            self.model.train(training)

    def _decode(self, requests, greedy):
        import torch

        device = next(self.model.parameters()).device
        n = len(requests)
        width = max(len(r.prefix) for r in requests)
        limit = max(r.max_tokens for r in requests)
        generators = [torch.Generator(device=device).manual_seed(r.seed) for r in requests]
        ids = torch.tensor(
            [[self.pad] * (width - len(r.prefix)) + list(r.prefix) for r in requests],
            device=device,
        )
        lengths = torch.tensor([len(r.prefix) for r in requests], device=device)
        mask = (torch.arange(width, device=device) >= width - lengths[:, None]).long()
        positions = (mask.cumsum(1) - 1).clamp_min_(0)
        cache_args = {}
        active = list(range(n))
        slots = torch.arange(n, device=device)
        tokens = [[] for _ in requests]
        scores = torch.zeros((n, limit), dtype=torch.float32, device=device)

        for step in range(limit):
            out = self.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
                **cache_args,
            )
            # HF 4.57 and 5.27 expose the same KV cache under different names.
            name = "cache" if hasattr(out, "cache") else "past_key_values"
            cache = getattr(out, name)
            cache_args = {name: cache}
            logp = (out.logits[:, -1].float() / GRPO.temperature).log_softmax(-1)

            if greedy:
                # Greedy diagnostic actions never enter the policy loss.
                ids = out.logits[:, -1].argmax(-1, keepdim=True)
            else:
                # Gumbel-max: -log(Exp(1)) is standard Gumbel. A generator per row
                # preserves streams across reordering and early exits of other rows.
                noise = torch.empty_like(logp)
                for row, slot in enumerate(active):
                    noise[row].exponential_(generator=generators[slot])
                ids = (logp - noise.log_()).argmax(-1, keepdim=True)
            scores[slots, step] = logp.gather(1, ids).squeeze(1)

            # One token transfer for the whole live batch. Scores stay on-device
            # until the turn ends. Retain EOS and drop rows at their own limits.
            keep = []
            for row, token in enumerate(ids.flatten().tolist()):
                slot = active[row]
                tokens[slot].append(token)
                if token != self.eos and step + 1 < requests[slot].max_tokens:
                    keep.append(row)
            if not keep:
                break

            positions = positions[:, -1:] + 1
            mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
            if len(keep) != len(active):
                indices = torch.tensor(keep, device=device)
                cache.batch_select_indices(indices)
                active = [active[row] for row in keep]
                slots = slots.index_select(0, indices)
                ids = ids.index_select(0, indices)
                mask = mask.index_select(0, indices)
                positions = positions.index_select(0, indices)

        result = []
        for ids, row in zip(tokens, scores.tolist(), strict=True):
            logprobs = tuple(row[: len(ids)])
            if not all(math.isfinite(value) for value in logprobs):
                raise ValueError("Non-finite GRPO sampling log probability")
            result.append(Sample(tuple(ids), logprobs))
        return result
