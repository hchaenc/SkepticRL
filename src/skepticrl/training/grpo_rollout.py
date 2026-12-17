"""Turn-wise GRPO data from isolated, risk-calibrated Train episodes."""

import math
from collections import Counter
from dataclasses import dataclass
from statistics import fmean, pstdev

from ..agents.loop import agent_turns
from ..benchmark.store import digest, encode
from ..env import make
from ..evaluation.exploration import _SOURCES, _receipt, _task_stats
from ..evaluation.replay import episode_behavior
from ..evaluation.runner import episode_row
from ..evaluation.skills import skill_flags
from ..grader import Outcome
from ..models.hf_behavior import decode_completion, prompt_ids
from .grpo_protocol import GRPO, ROLLOUTS
from .qwen_tokens import CONTEXT
from .sampling import plan_cases


@dataclass(frozen=True)
class Request:
    """The only data the sampler receives. Prefix excludes left padding."""

    prefix: tuple[int, ...]
    max_tokens: int
    seed: int


@dataclass(frozen=True)
class Sample:
    """Exactly the emitted tokens and their normalized sampling log probabilities."""

    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]


@dataclass(frozen=True)
class Turn:
    request: Request
    sample: Sample

    @property
    def loss_mask(self):
        return (0,) * len(self.request.prefix) + (1,) * len(self.sample.token_ids)


@dataclass(frozen=True)
class Episode:
    turns: tuple[Turn, ...]
    row: dict
    advantage: float

    @property
    def generated(self):
        return sum(len(turn.sample.token_ids) for turn in self.turns)


def _check_size(size):
    if type(size) is not int or size not in (ROLLOUTS, ROLLOUTS // 2):
        raise ValueError("Expected a full task group or one paired branch")


def advantages(rewards, *, size=ROLLOUTS):
    """Center within one task. Preserve reward units across tasks, including small cost gaps."""
    _check_size(size)
    if len(rewards) != size or any(not math.isfinite(r) for r in rewards):
        raise ValueError(f"Expected {size} finite terminal rewards")
    mean, std = fmean(rewards), pstdev(rewards)
    if std <= 1e-12:
        return (0.0,) * size
    return tuple(value - mean for value in rewards)


def _row(env, public, result):
    row = episode_row(env, public, GRPO.prompt, result["final"], 0.0)
    row.pop("latency_ms")
    calls = [e["action"] for e in env.trace if e["action"]["name"] != "format_error"]
    return {
        **row,
        "actions": [e["action"]["name"] for e in env.trace],
        "arguments_sha256": digest(encode(calls)),
        "behavior": episode_behavior(env),
        "skills": skill_flags(env.trace),
        "format_errors": result["format_errors"],
        "truncations": result["truncations"],
    }


def collect_group(index, tokenizer, sampler, *, seed=42):
    """Complete one RL task, dropping finished rows from subsequent generation batches.

    Indices are resolved here. The interface cannot accept a Dev case or a fault
    label. A missing or malformed sampler result invalidates the whole group.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative sampling seed")
    case = plan_cases("rl", 1, offset=index)[0]
    envs = [make(**case.options) for _ in range(ROLLOUTS)]
    streams = [("grpo-train-v1", seed, case.task_id, i) for i in range(ROLLOUTS)]
    return _collect_batch(envs, streams, tokenizer, sampler, size=ROLLOUTS)[0]


def _collect_batch(envs, streams, tokenizer, sampler, *, size):
    """Share the agent loop across eight slots, then center in contiguous groups."""
    _check_size(size)
    if len(envs) != ROLLOUTS or len(streams) != ROLLOUTS or len(set(streams)) != ROLLOUTS:
        raise ValueError("Expected eight independent GRPO streams")
    public = envs[0].reset()
    if any(env.reset() != public for env in envs[1:]):
        raise ValueError("Different public tasks in one GRPO batch")
    for key in ("max_tool_calls", "max_generation_tokens", "max_repeats", "penalty"):
        if public[key] != getattr(GRPO, key):
            raise ValueError(f"Unexpected environment setting {key}")
    loops = [
        agent_turns(
            env,
            GRPO.prompt,
            max_tokens=GRPO.max_tokens,
            format_retries=GRPO.format_retries,
            guidance=GRPO.guidance,
            tool_version=GRPO.tool_version,
        )
        for env in envs
    ]
    live = {i: next(loop) for i, loop in enumerate(loops)}
    histories = [[] for _ in envs]
    rows = {}
    while live:
        requests = []
        for i, (messages, tools, limit) in live.items():
            prefix = tuple(prompt_ids(tokenizer, messages, tools))
            if not prefix or limit <= 0 or len(prefix) + limit > CONTEXT:
                raise ValueError("Invalid GRPO context or budget")
            # Derive streams by stable slot and turn, never by the current batch size.
            key = [*streams[i], len(histories[i])]
            requests.append(Request(prefix, limit, int(digest(encode(key))[:16], 16)))
        samples = sampler(requests)
        if len(samples) != len(requests):
            raise ValueError("Incomplete GRPO rollout batch")
        pending = {}
        for i, request, sample in zip(live, requests, samples, strict=True):
            if (
                not isinstance(sample, Sample)
                or len(sample.logprobs) != len(sample.token_ids)
                or any(not math.isfinite(v) or v > 0 for v in sample.logprobs)
            ):
                raise ValueError("Missing or invalid sampling log probabilities")
            reply = decode_completion(
                tokenizer, list(sample.token_ids), len(request.prefix), request.max_tokens
            )
            histories[i].append(Turn(request, sample))
            try:
                pending[i] = loops[i].send((reply, 0.0))
            except StopIteration as finished:
                rows[i] = _row(envs[i], public, finished.value)
        live = pending
    groups = []
    for start in range(0, ROLLOUTS, size):
        slots = range(start, start + size)
        adv = advantages([rows[i]["reward"] for i in slots], size=size)
        groups.append(
            tuple(Episode(tuple(histories[i]), rows[i], a) for i, a in zip(slots, adv, strict=True))
        )
    return tuple(groups)


def group_metrics(group, *, size=ROLLOUTS):
    """Keep cheap failures and cost-only variation visible alongside the reward."""
    rows = [episode.row for episode in group]
    _check_size(size)
    if len(rows) != size:
        raise ValueError("Missing rollouts")
    stats = _task_stats(rows)
    return {
        "risk": rows[0]["risk"],
        "mean_reward": fmean(r["reward"] for r in rows),
        "mean_abs_advantage": fmean(abs(e.advantage) for e in group),
        "nonzero_advantages": sum(abs(e.advantage) > 1e-12 for e in group),
        "mean_cost": fmean(r["cost"] for r in rows),
        "successes": sum(r["success"] for r in rows),
        "receipts": sum(_receipt(r) for r in rows),
        "direct_submissions": sum(r["submitted"] and not r["skills"]["any_check"] for r in rows),
        "refusals": sum(r["abstained"] for r in rows),
        "valid_refusals": sum(r["outcome"] == Outcome.ABSTAIN for r in rows),
        "format_errors": sum(r["format_errors"] for r in rows),
        "truncations": sum(r["truncations"] for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "generated_tokens": sum(e.generated for e in group),
        "turns": sum(len(e.turns) for e in group),
        **{k: stats[k] for k in ("source", "reward_std", "direct_and_checked", "rescue")},
    }


def advantage_by_source(reports, *, size=ROLLOUTS):
    """Each group has the same draw count, so group and rollout means agree."""
    _check_size(size)
    result = {}
    for source in _SOURCES:
        means = [r["mean_abs_advantage"] for r in reports if r["source"] == source]
        result[source] = {
            "groups": len(means),
            "rollouts": len(means) * size,
            "mean_abs_advantage": fmean(means) if means else None,
        }
    return result
