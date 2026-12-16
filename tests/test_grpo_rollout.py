"""Exercise task isolation and batching even on a CPU without model weights."""

import json
import math
from statistics import fmean, pstdev

import pytest

from skepticrl.agents.loop import RETRY_INSTRUCTION
from skepticrl.training.grpo_protocol import GRPO, ROLLOUTS
from skepticrl.training.grpo_rollout import (
    Sample,
    advantage_by_source,
    advantages,
    collect_group,
    group_metrics,
)
from skepticrl.training.qwen_tokens import EOS


def test_group_centering_has_fixed_size_and_zero_variance_rule():
    adv = advantages([0, 1, 2, 3, 4, 5, 6, 7])
    assert fmean(adv) == pytest.approx(0)
    assert adv == tuple(i - 3.5 for i in range(8))
    assert pstdev(adv) == pytest.approx(pstdev(range(8)))
    assert advantages([0.1] * 7 + [0.1 + 1e-14]) == (0.0,) * ROLLOUTS
    for invalid in ([1] * 7, [1] * 7 + [math.nan], [math.inf] * 8):
        with pytest.raises(ValueError):
            advantages(invalid)


def test_cost_gaps_remain_small_relative_to_mixed_success_gaps():
    assert advantages([0.95, 0.90] * 4) == pytest.approx((0.025, -0.025) * 4)
    assert advantages([0.5, -1] * 4) == pytest.approx((0.75, -0.75) * 4)


def test_advantage_summary_counts_all_draws_and_distinguishes_missing_from_zero():
    summary = advantage_by_source(
        [
            {"source": "cost_only", "mean_abs_advantage": 0.01},
            {"source": "cost_only", "mean_abs_advantage": 0.03},
            {"source": "constant", "mean_abs_advantage": 0.0},
        ]
    )
    assert summary["cost_only"] == {"groups": 2, "rollouts": 16, "mean_abs_advantage": 0.02}
    assert summary["constant"] == {"groups": 1, "rollouts": 8, "mean_abs_advantage": 0.0}
    for source in ("mixed_success_failure", "failure_only_variation"):
        assert summary[source] == {"groups": 0, "rollouts": 0, "mean_abs_advantage": None}


class Tokenizer:
    def __init__(self):
        self.histories = []

    def __len__(self):
        return EOS + 1

    def apply_chat_template(self, history, **options):
        assert not options["enable_thinking"] and options["add_generation_prompt"]
        assert not {"task_id", "seed", "fault", "track"} & json.loads(history[1]["content"]).keys()
        self.histories.append(history)
        return json.dumps(history) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        if ids == [1]:
            return "bad format"
        if ids == [2]:
            return '<tool_call>{"name":"abstain","arguments":{"reason_code":"insufficient_budget","evidence_handles":[]}}</tool_call>'
        raise AssertionError("Unexpected tool token")


def test_early_exit_and_two_repairs_keep_real_prefixes_and_masks():
    tokenizer = Tokenizer()
    batches = []

    def sampler(requests):
        batches.append(requests)
        return [
            Sample((2 if i == 0 and len(batches) == 1 else 1, EOS), (-1.0, -0.2))
            for i in range(len(requests))
        ]

    group = collect_group(0, tokenizer, sampler)
    assert [len(b) for b in batches] == [8, 7, 7]
    assert len({r.prefix for r in batches[0]}) == 1
    assert len({r.seed for b in batches for r in b}) == 22
    assert len(group[0].turns) == 1 and group[0].row["abstained"]
    assert all(len(e.turns) == 3 and e.row["format_errors"] == 3 for e in group[1:])
    assert group_metrics(group)["source"] == "failure_only_variation"
    episode = group[1]
    assert episode.generated == episode.row["tokens"] == 6
    assert [t.request for t in episode.turns] == [batches[0][1], batches[1][0], batches[2][0]]
    last = tokenizer.histories[-1]
    assert [m["role"] for m in last] == ["system", "user", "user", "user"]
    assert json.loads(last[-1]["content"])["instruction"] == RETRY_INSTRUCTION
    assert json.loads(last[-1]["content"])["remaining_tokens"] == GRPO.max_generation_tokens - 4
    for turn in episode.turns:
        assert b"bad format" not in bytes(turn.request.prefix)
        assert turn.loss_mask == (0,) * len(turn.request.prefix) + (1, 1)
        assert turn.sample.token_ids == (1, EOS)
    assert all(t.request.max_tokens == GRPO.max_tokens for t in episode.turns)


@pytest.mark.parametrize(
    "sample",
    [
        None,
        Sample((EOS,), ()),
        Sample((EOS,), (math.nan,)),
        Sample((EOS,), (0.1,)),
        Sample((EOS, EOS), (0, 0)),
        Sample((2,), (-1,)),
    ],
)
def test_bad_batch_fails_as_a_whole(sample):
    with pytest.raises(ValueError):
        collect_group(1, Tokenizer(), lambda requests: [sample] * ROLLOUTS if sample else [])


def test_constant_failures_never_invent_policy_gradient():
    group = collect_group(1, Tokenizer(), lambda reqs: [Sample((1, EOS), (-1, -1))] * len(reqs))
    assert all(e.advantage == 0 for e in group)
    stats = group_metrics(group)
    assert stats["source"] == "constant"
    assert stats["nonzero_advantages"] == stats["receipts"] == 0
    assert stats["format_errors"] == 24
    assert stats["outcomes"] == {"format_error": 8}
