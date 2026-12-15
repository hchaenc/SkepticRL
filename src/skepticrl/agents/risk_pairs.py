"""Offline, within-task risk intervention on clean remaining Dev states only."""

import json
from collections import Counter
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from ..benchmark.store import digest, encode, load_split, open_case
from ..env import OrdersEnv
from ..evaluation.risk_response import HIGH, LOW, RESAMPLES, SEED, paired_response
from ..scenario import RISK_GRID
from ..training.dialogue import _Playback, json_line
from ..training.qwen_tokens import (
    TOKENIZER_DIR,
    TOKENIZER_FILES,
    _encode_turn,
    check_limits,
    load_tokenizer,
)
from ..training.teachers import teacher_actions
from .batch import remaining_cases
from .loop import run_agent
from .prompts import initial_messages
from .protocol import TEMPERATURE
from .schemas import tools_for
from .study import REVISION, study_runs

_AB = study_runs("remaining", "vllm")["AB"]
_EXCLUSIONS = ("not_clean", "visible_anomaly", "insufficient_budget_or_calls", "no_full_replica")


@dataclass(frozen=True)
class RiskPrompt:
    """Private iterator row. Only messages and tools may enter a model request."""

    task_id: str
    failure_rate: float
    messages: list[dict]
    tools: list[dict]


class _DecisionPoint(Exception):
    """Stop the agent loop before executing or revealing a discretionary action."""


class _Primary(_Playback):
    """Produce canonical calls using the same wire format and feedback as live evaluation."""

    def __init__(self, task, tokenizer):
        super().__init__([])
        self.plan = teacher_actions(task, "direct")
        self.tokenizer = tokenizer
        self.remaining = task["max_generation_tokens"]
        self.history = []

    def generate(self, messages, tools, *, max_tokens, seed):
        if self.index:
            feedback = json.loads(messages[-1]["content"])
            action = self.plan.send(feedback["observation"])
            self.history.append(messages[-1])
        else:
            self.history = messages.copy()
            action = next(self.plan)
        if action["name"] == "compute":
            self.messages = messages
            raise _DecisionPoint
        if action["name"] not in ("query_orders", "merge"):
            raise ValueError("Unexpected forced primary action")
        self.actions.append(action)
        reply = super().generate(messages, tools, max_tokens=max_tokens, seed=seed)
        # The Qwen template needs structured arguments. Retain strings on the HTTP wire.
        call = deepcopy(reply.message)
        call["tool_calls"][0]["function"]["arguments"] = action["arguments"]
        ids, start = _encode_turn(self.tokenizer, tools, self.history, call)
        debit = len(ids) - start
        self.remaining = check_limits(start, debit, self.remaining, terminal=False)
        self.history.append(call)
        return replace(reply, prompt_tokens=start, completion_tokens=debit)


def _prefix(env, task, tokenizer):
    playback = _Primary(task, tokenizer)
    try:
        run_agent(
            env,
            playback,
            _AB.prompt,
            seed=_AB.seed,
            format_retries=0,
            guidance=_AB.guidance,
            tool_version=_AB.tool_version,
        )
    except _DecisionPoint:
        return playback.messages
    raise ValueError("Forced primary replay terminated before the decision")


def _exclude(messages) -> str | None:
    task = json.loads(messages[1]["content"])
    feedback = [json.loads(m["content"]) for m in messages[3::2]]
    observations = [f["observation"] for f in feedback]
    pages = [obs for obs in observations if "next_cursor" in obs]
    if (
        not pages
        or pages[-1]["next_cursor"] is not None
        or any(
            obs.get("error") or not obs.get("handle") or obs["conflicts"] for obs in observations
        )
        or sum(page["row_count"] for page in pages) != observations[-1]["distinct_ids"]
    ):
        return "visible_anomaly"
    # Each independent route must be feasible separately, including compute + submit.
    costs = task["costs"]
    budget = feedback[-1]["remaining_budget"] - costs["compute"] - costs["submit_answer"]
    calls = feedback[-1]["remaining_calls"] - 2
    if calls < 1 or budget < max(costs["count_orders"], costs["get_metadata"]):
        return "insufficient_budget_or_calls"
    # On a clean Dev snapshot the replica has exactly the same page count.
    merge = int(len(pages) > 1)
    if (
        calls < len(pages) + merge
        or budget < len(pages) * costs["query_replica"] + merge * costs["merge"]
    ):
        return "no_full_replica"
    return None


def _matrix(records, excluded, tokenizer) -> Iterator[tuple[RiskPrompt, OrdersEnv]]:
    tools = tools_for(_AB.tool_version)
    for record in records:
        if record["track"] != "deployment":
            continue
        env = open_case(record)
        if env._world.fault != "clean":
            excluded["not_clean"] += 1
            continue
        task = env.reset()
        messages = _prefix(env, task, tokenizer)
        reason = _exclude(messages)
        if reason:
            excluded[reason] += 1
            continue
        # Never regenerate the world from a counterfactual prior. Demand exact wire
        # equality after changing just the named scalar, including field ordering.
        original = json.loads(messages[1]["content"])
        if original.get("failure_rate") != task["failure_rate"]:
            raise ValueError("Unrecognized public risk field")
        for risk in RISK_GRID:
            header = initial_messages(
                {**task, "failure_rate": risk}, _AB.prompt, guidance=_AB.guidance
            )
            expected = json.dumps(
                {**original, "failure_rate": risk}, ensure_ascii=False, allow_nan=False
            )
            if json_line(header) != json_line([messages[0], {**messages[1], "content": expected}]):
                raise ValueError("Risk intervention changed another prompt field")
            yield (
                RiskPrompt(
                    record["task_id"], risk, header + deepcopy(messages[2:]), deepcopy(tools)
                ),
                env,
            )


def iter_risk_pairs(root: Path) -> Iterator[RiskPrompt]:
    """One isolated request per task × risk, ordered by frozen manifest then grid."""
    _, records = load_split(root, "dev")
    for row, _ in _matrix(remaining_cases(records), Counter(), load_tokenizer(TOKENIZER_DIR)):
        yield row


def _control(messages, env):
    """Replay Adaptive+ through the identical public prefix. No model sees this choice."""
    plan = teacher_actions(json.loads(messages[1]["content"]), "adaptive_plus")
    action = next(plan)
    for message, feedback in zip(messages[2::2], messages[3::2], strict=True):
        fn = message["tool_calls"][0]["function"]
        if action != {"name": fn["name"], "arguments": json.loads(fn["arguments"])}:
            raise ValueError("Adaptive+ diverged from forced primary prefix")
        action = plan.send(json.loads(feedback["content"])["observation"])
    if action["name"] not in ("compute", "count_orders", "query_replica"):
        raise ValueError("Unexpected Adaptive+ decision")
    # Execute on an isolated copy so later priors see the same world and receipts.
    result = deepcopy(env).step(action, schema_validated=True)
    if result["done"] or not result["observation"].get("handle"):
        raise ValueError("Adaptive+ control did not obtain a valid receipt")
    return action["name"]


def risk_plan(root: Path) -> dict:
    """Return only aggregate design, request hashes and scripted control counts."""
    manifest, records = load_split(root, "dev")
    cases = remaining_cases(records)
    excluded = Counter(dict.fromkeys(_EXCLUSIONS, 0))
    counts = {risk: Counter() for risk in RISK_GRID}
    prompts = sha256()
    observations = []
    for row, env in _matrix(cases, excluded, load_tokenizer(TOKENIZER_DIR)):
        prompts.update(json_line(vars(row)))
        decision = _control(row.messages, env)
        counts[row.failure_rate][decision] += 1
        observations.append((row.task_id, row.failure_rate, decision != "compute"))
    deployment = sum(case["track"] == "deployment" for case in cases)
    eligible = deployment - sum(excluded.values())
    if not eligible or any(c.total() != eligible for c in counts.values()):
        raise ValueError("Empty or incomplete paired risk grid")
    task_ids = list(dict.fromkeys(task_id for task_id, _, _ in observations))
    report = {
        "protocol": "dev-risk-pairs-v1",
        "dev_sha256": manifest["sha256"],
        "remaining_deployment_tasks": deployment,
        "excluded": dict(excluded),
        "eligible_tasks": eligible,
        "risk_grid": list(RISK_GRID),
        "prompts_per_model": eligible * len(RISK_GRID),
        "prompts_sha256": prompts.hexdigest(),
        "models": ["base", "full", "selective"],
        "revision": REVISION,
        "tokenizer_sha256": dict(TOKENIZER_FILES),
        "prefix": "exhaust_primary_then_merge_if_multiple",
        "remaining_tokens": "episode_minus_qwen_non_thinking_forced_calls_including_eos",
        "prompt": _AB.prompt,
        "guidance": _AB.guidance,
        "tool_version": _AB.tool_version,
        "enable_thinking": _AB.enable_thinking,
        "temperature": TEMPERATURE,
        "seed": _AB.seed,
        "max_tokens": _AB.max_tokens,
        "format_retries": 0,
        "endpoint": "first_unforced_count_primary_metadata_or_replica_receipt_over_all_tasks",
        "contrast": {
            "high": HIGH,
            "low": LOW,
            "paired_unit": "task",
            "resamples": RESAMPLES,
            "seed": SEED,
        },
        "adaptive_response": paired_response(task_ids, observations),
        "adaptive_plus": [
            {
                "failure_rate": risk,
                "compute": c["compute"],
                "count_orders": c["count_orders"],
                "query_replica": c["query_replica"],
                "checked": c.total() - c["compute"],
            }
            for risk, c in counts.items()
        ],
    }
    return {**report, "protocol_sha256": digest(encode(report))}
