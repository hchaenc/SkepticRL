"""Exercise two independent sets of rewards in one eight-slot generation batch."""

import json
import zlib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import pytest

from skepticrl.agents.loop import run_agent
from skepticrl.env import make
from skepticrl.scenario import Settings, sample_fault
from skepticrl.training import grpo_paired_metrics as metrics
from skepticrl.training import grpo_paired_rollout as paired
from skepticrl.training.grpo_protocol import GRPO
from skepticrl.training.grpo_rollout import Sample, advantage_by_source, advantages, group_metrics
from skepticrl.training.qwen_tokens import EOS
from skepticrl.training.sampling import plan_cases


class Tokenizer:
    """Reversible short token fixture for both serial and batched calls."""

    def __len__(self):
        return EOS + 1

    def apply_chat_template(self, history, **kwargs):
        public = json.loads(history[1]["content"])
        assert not {"seed", "fault", "branch", "task_id", "reward", "track"} & public.keys()
        assert 0 < public["failure_rate"] < 1
        return json.dumps(history) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, text, **kwargs):
        return list(zlib.compress(text.encode()))

    def decode(self, ids, **kwargs):
        return zlib.decompress(bytes(ids)).decode()


def test_subtype_follows_simulator_law_without_changing_public_risk():
    faults = Counter()
    for seed in range(9_500_000, 9_505_000):
        cfg = Settings(seed=seed, failure_rate=0.01)
        observed = paired.fault_for(cfg)
        assert observed == sample_fault(replace(cfg, failure_rate=1.0))
        assert observed == paired.fault_for(replace(cfg, failure_rate=0.8))
        assert cfg.risk == 0.01
        faults[observed] += 1
    assert set(faults) == {"truncation", "stale", "unrecoverable", "unrecoverable_stale"}
    for kind, count in faults.items():
        expected = 0.15 if kind.startswith("unrecoverable") else 0.35
        assert count / 5000 == pytest.approx(expected, abs=0.025)


@pytest.mark.parametrize("index", [880_000, 880_001, 880_004, 880_007])
def test_public_prefix_serial_replay_and_local_centering(monkeypatch, index):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_grpo_rollouts import _Record

    case = plan_cases("rl", 1, offset=index)[0]
    settings = Settings(**case.options)
    fault = paired.fault_for(settings)
    tok = Tokenizer()
    tapes = []
    for hidden in ("clean", fault):
        for policy in ("standard", "verify"):
            backend = _Record(tok, policy)
            run_agent(
                make(**(case.options | {"fault": hidden})),
                backend,
                GRPO.prompt,
                seed=42,
                max_tokens=GRPO.max_tokens,
                format_retries=GRPO.format_retries,
                guidance=GRPO.guidance,
                tool_version=GRPO.tool_version,
            )
            tapes.extend([backend.tape, backend.tape.copy()])

    batches = []

    def play(requests):
        batches.append(requests)
        replies = []
        for req, tape in zip(requests, (t for t in tapes if t), strict=True):
            prefix, limit, ids = tape.popleft()
            assert (req.prefix, req.max_tokens) == (prefix, limit)
            replies.append(Sample(ids, (0.0,) * len(ids)))
        return replies

    clean, bad = paired.collect_paired(index, tok, play)
    assert not any(tapes) and len(batches[0]) == 8 and len(batches[-1]) < 8
    assert len({req.seed for batch in batches for req in batch}) == sum(map(len, batches))
    decision = clean[0].row["actions"].index("compute")
    for turn in range(decision + 1):
        assert len({e.turns[turn].request.prefix for e in (*clean, *bad)}) == 1
    for group, hidden in ((clean, "clean"), (bad, fault)):
        assert len(group) == 4 and {e.row["fault"] for e in group} == {hidden}
        assert all(e.row["risk"] == settings.risk and e.generated == e.row["tokens"] for e in group)
        mean = fmean(e.row["reward"] for e in group)
        assert [e.advantage for e in group] == pytest.approx(
            [e.row["reward"] - mean for e in group]
        )
    good_stats, bad_stats = [group_metrics(g, size=4) for g in (clean, bad)]
    assert good_stats["source"] == "cost_only" and good_stats["successes"] == 4
    assert bad_stats["source"] == "mixed_success_failure" and bad_stats["successes"] == 2
    assert bad_stats["rescue"] and not good_stats["rescue"]
    task = metrics.record((clean, bad), index)
    summary = metrics.summarize([task])
    p = settings.risk
    assert summary["weighted"]["success_rate"] == pytest.approx(1 - p / 2)
    assert summary["raw"]["success_rate"] == 0.75
    assert summary["weighted"]["mean_reward"] == pytest.approx(
        (1 - p) * good_stats["mean_reward"] + p * bad_stats["mean_reward"]
    )
    band = next(b for b in summary["by_band"].values() if b["groups"])
    assert band["direct_submissions"] == 4
    assert band["branches"]["conditional_fault"]["mixed_rescues"] == 1
    assert band["branches"]["clean"]["both_routes"] == 1
    assert band["branches"]["clean"]["mixed_rescues"] == 0
    with pytest.raises(ValueError, match="reversed"):
        metrics.record((bad, clean), index)
    summary = advantage_by_source([good_stats, bad_stats], size=4)
    assert summary["cost_only"]["rollouts"] == summary["mixed_success_failure"]["rollouts"] == 4
    with pytest.raises(ValueError, match="Missing rollouts"):
        group_metrics(clean)


def test_completed_rows_leave_other_streams_unchanged_and_ties_stay_local():
    tok = Tokenizer()
    abstain = '<tool_call>{"name":"abstain","arguments":{"reason_code":"insufficient_budget","evidence_handles":[]}}</tool_call>'

    def answer(text):
        ids = tuple(tok.encode(text)) + (EOS,)
        return Sample(ids, (-1.0,) * len(ids))

    def collect(finish, seed=42):
        first = True

        def sample(requests):
            nonlocal first
            batch = [
                answer(abstain if first and slot < finish else "bad format")
                for slot in range(len(requests))
            ]
            first = False
            return batch

        return paired.collect_paired(880_000, tok, sample, seed=seed)

    group, others = collect(4)
    assert len(group[0].turns) == 1 and len(others[0].turns) == 3
    assert group[0].row["reward"] != others[0].row["reward"]
    assert all(e.advantage == 0 for e in (*group, *others))
    row = metrics.record((group, others), 880_000)
    branch = row["branches"]["conditional_fault"]
    branch.update(
        loss_contribution=0.0,
        scored_tokens=0,
        outside_clip=0,
        drift_rmse=None,
        max_reference_shift=None,
        max_logprob_drift=None,
        sampled_kl=None,
    )
    budget = others[0].row["budget"]
    metrics.verify_evidence(branch, budget)
    for patch in (
        {"direct": True},
        {"abstained": True},
        {"turns": 21},
        {"format_errors": 0},
        {"format_errors": 4, "turns": 4},
        {"tokens": 4096},
    ):
        bad = {**branch, "attempts": [branch["attempts"][0] | patch, *branch["attempts"][1:]]}
        with pytest.raises(ValueError, match="Invalid attempt"):
            metrics.verify_evidence(bad, budget)
    assert collect(0)[1] == others
    assert collect(4, seed=43)[1][0].turns[0].request.seed != others[0].turns[0].request.seed


def test_mismatched_public_history_rejected_before_inference(monkeypatch):
    monkeypatch.setattr(paired, "_prefix", lambda options, fault: fault)
    with pytest.raises(ValueError, match="public decision"):
        paired.collect_paired(880_000, None, None)


def test_explicit_branch_size_only():
    assert advantages([1.0, 0.9] * 2, size=4) == pytest.approx([0.05, -0.05] * 2)
    for size in (True, 4.0, 0, 2, 8):
        with pytest.raises(ValueError):
            advantages([0.0] * 4, size=size)
