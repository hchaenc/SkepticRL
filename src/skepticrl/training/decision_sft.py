"""Rebuild original and matched-risk decisions for Full's SFT dialogues only."""

import json
from copy import deepcopy

from ..agents.compact_plan import RISK_LEVELS
from ..agents.prompts import initial_messages
from ..agents.risk_calls import chat_ids
from ..agents.risk_pairs import _AB, RiskPrompt, _control, _exclude, _prefix
from ..agents.schemas import tools_for
from ..benchmark.store import digest, open_case
from .dialogue import json_line
from .freeze import DEFAULT_OUT, TOKENS
from .mix import mix_case
from .route_audit import _checked_calls
from .sft import load_plan
from .token_export import CORPUS, _source


def _records(plan):
    """Use one copy per dialogue, matching the frozen first epoch and its disjoint holdout."""
    _source(CORPUS)
    train = {i for group in plan.groups if group["epoch"] == 1 for i in group["indices"]}
    validation = set(plan.validation)
    expected = set(range(len(train) + len(validation)))
    if train & validation or train | validation != expected:
        raise ValueError("Invalid SFT partition")
    with (
        (CORPUS / "candidates.jsonl").open("rb") as audit,
        (CORPUS / "sft.jsonl").open("rb") as chats,
    ):
        selected = (r for r in map(json.loads, audit) if r["selected"])
        for i, row, raw in zip(range(len(expected)), selected, chats, strict=True):
            if row["example_index"] != i or row["example_sha256"] != digest(raw):
                raise ValueError("Mismatched candidate and SFT dialogue")
            if row["lesson"] != "standard":
                continue
            turns = plan.read(i)
            _, first = _checked_calls(row, json.loads(raw), turns)
            if row["reasons"][first] == "optional_route":
                yield "train" if i in train else "validation", row, turns[first]


def _levels(source_risk, eligible):
    """One request may contribute to both the natural and matched-risk analyses."""
    risks = RISK_LEVELS if eligible else ()
    for risk in dict.fromkeys((*risks, source_risk)):
        yield risk, risk == source_risk, risk in risks


def _variant(prompt, task, risk):
    """Preserve the exact wire history, except for the one published scalar."""
    header = initial_messages({**task, "failure_rate": risk}, _AB.prompt, guidance=_AB.guidance)
    system, user = prompt.messages[:2]
    public = json.loads(user["content"])
    expected = json.dumps({**public, "failure_rate": risk}, ensure_ascii=False, allow_nan=False)
    if public["failure_rate"] != prompt.failure_rate or json_line(header) != json_line(
        [system, {**user, "content": expected}]
    ):
        raise ValueError("Intervention changed another SFT prompt field")
    return RiskPrompt(
        prompt.task_id, risk, header + deepcopy(prompt.messages[2:]), deepcopy(prompt.tools)
    )


def sft_points(tokenizer):
    """Yield private metadata, wire prompt and post-scan environment. Pass only the prompt to HF."""
    plan = load_plan(DEFAULT_OUT, TOKENS, "train")
    tools = tools_for(_AB.tool_version)
    for split, row, turn in _records(plan):
        case = mix_case(row["stream"], row["index"])
        if case.task_id != row["task_id"] or row["teacher"] != "adaptive_plus":
            raise ValueError("Unexpected SFT case or Standard teacher")
        env = open_case({**vars(case), "snapshot_sha256": row["snapshot_sha256"]})
        task = env.reset()
        messages = _prefix(env, task, tokenizer)
        original = RiskPrompt(case.task_id, row["risk"], messages, tools)
        if chat_ids(original, tokenizer) != turn["input_ids"][: turn["prompt_length"]]:
            raise ValueError("SFT first decision no longer matches the stored training prefix")
        clean = env._world.fault == "clean"
        eligible = clean and _exclude(messages) is None
        for risk, natural, paired in _levels(row["risk"], eligible):
            prompt = _variant(original, task, risk)
            teacher = _control(prompt.messages, env)
            if natural and teacher != row["route"]:
                raise ValueError("Standard teacher disagrees with the original first decision")
            yield (
                {
                    "split": split,
                    "task_id": case.task_id,
                    "source_risk": row["risk"],
                    "risk": risk,
                    "natural": natural,
                    "paired": paired,
                    "teacher": teacher,
                    "pages": row["primary_pages"],
                    "stream": row["stream"],
                    "clean": clean,
                },
                prompt,
                env,
            )
