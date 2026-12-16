"""Rehearse the exact Qwen tool protocol on consecutive RL tasks. No optimizer or model."""

import argparse
import json
from collections import deque

from skepticrl.agents.loop import run_agent
from skepticrl.benchmark.store import digest, encode
from skepticrl.env import make
from skepticrl.models.hf_behavior import decode_completion, prompt_ids
from skepticrl.models.mock import MockBackend
from skepticrl.training.grpo_adapter import training_tokenizer
from skepticrl.training.grpo_protocol import GRPO, ROLLOUTS
from skepticrl.training.grpo_rollout import (
    Sample,
    advantage_by_source,
    collect_group,
    group_metrics,
)
from skepticrl.training.qwen_tokens import EOS
from skepticrl.training.sampling import plan_cases


class _Record:
    """Write public scripted calls as Qwen tokens, then execute them through the real parser."""

    def __init__(self, tokenizer, policy):
        self.tokenizer = tokenizer
        self.policy = MockBackend(policy)
        self.tape = deque()

    def generate(self, messages, tools, *, max_tokens, seed):
        prefix = prompt_ids(self.tokenizer, messages, tools)
        response = self.policy.generate(messages, tools, max_tokens=max_tokens, seed=seed)
        fn = response.message["tool_calls"][0]["function"]
        body = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
        text = "<tool_call>\n" + json.dumps(body, ensure_ascii=False) + "\n</tool_call>"
        ids = self.tokenizer.encode(text, add_special_tokens=False) + [EOS]
        self.tape.append((tuple(prefix), max_tokens, tuple(ids)))
        return decode_completion(self.tokenizer, ids, len(prefix), max_tokens)


def rehearse(index, tokenizer):
    case = plan_cases("rl", 1, offset=index)[0]
    scripts, expected = [], []
    for policy in ("standard", "verify"):
        backend = _Record(tokenizer, policy)
        result = run_agent(
            make(**case.options),
            backend,
            GRPO.prompt,
            seed=42,
            max_tokens=GRPO.max_tokens,
            format_retries=GRPO.format_retries,
            guidance=GRPO.guidance,
            tool_version=GRPO.tool_version,
        )
        scripts.append(backend.tape)
        expected.append(result["final"]["reward"])
    tapes = [scripts[i % 2].copy() for i in range(ROLLOUTS)]
    sizes = []

    def play(requests):
        sizes.append(len(requests))
        batch = []
        for req, tape in zip(requests, (t for t in tapes if t), strict=True):
            prefix, limit, ids = tape.popleft()
            if (req.prefix, req.max_tokens) != (prefix, limit):
                raise ValueError("Batched and serial prompts or budgets differ")
            # Probability one under a scripted action. Never used for gradient updates.
            batch.append(Sample(ids, (0.0,) * len(ids)))
        return batch

    group = collect_group(index, tokenizer, play)
    if any(tapes) or [e.row["reward"] for e in group] != expected * (ROLLOUTS // 2):
        raise ValueError("Batched and serial trajectories differ")
    renderings = [
        [(t.request.prefix, t.request.max_tokens, t.sample.token_ids) for t in e.turns]
        for e in group
    ]
    return {
        **group_metrics(group),
        "live_batch_sizes": sizes,
        "tokens_sha256": digest(encode(renderings)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.groups < 1 or args.offset < 0:
        parser.error("Expected positive group count and nonnegative offset")
    tokenizer = training_tokenizer()
    rows = [rehearse(i, tokenizer) for i in range(args.offset, args.offset + args.groups)]
    print(
        json.dumps(
            {
                "backend": "scripted",
                "protocol": GRPO.sha256,
                "groups": rows,
                "advantage_by_source": advantage_by_source(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
