"""Standard AB wire-to-template alignment and one unforced decision per risk."""

import json
from copy import deepcopy

from ..evaluation.continuous_risk import TOOLS
from ..grader import Outcome
from ..training.qwen_tokens import check_limits
from .loop import _chat_fields, _parse
from .protocol import MAX_TOKENS
from .schemas import validate_action

_OPEN = '<tool_call>\n{"name": "'
_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def chat_ids(row, tokenizer):
    """Render the same history as chat inference, without forcing any assistant output."""
    history = deepcopy(row.messages)
    for message in history[2::2]:
        fn = message["tool_calls"][0]["function"]
        fn["arguments"] = json.loads(fn["arguments"])
    prompt = tokenizer.apply_chat_template(
        history, tools=row.tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not prompt.endswith(_HEADER):
        raise ValueError("Unexpected Qwen generation prefix")
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    remaining = json.loads(history[-1]["content"])["remaining_tokens"]
    check_limits(len(ids), 1, remaining, terminal=False)
    return ids


def probes(row, tokenizer, *, prefix=None):
    """Score every name token following a common forced opening, excluding arguments."""
    if prefix is None:
        prefix = chat_ids(row, tokenizer)
    remaining = json.loads(row.messages[-1]["content"])["remaining_tokens"]
    opening = tokenizer.encode(_OPEN, add_special_tokens=False)
    start = prefix + opening
    closing = tokenizer.encode('",', add_special_tokens=False)
    result = {}
    for name in TOOLS:
        tokens = tokenizer.encode(name, add_special_tokens=False)
        span = tokenizer.encode(_OPEN + name + '",', add_special_tokens=False)
        if not tokens or span != opening + tokens + closing:
            raise ValueError("Tool name does not align with the Qwen token boundaries")
        check_limits(len(prefix), len(opening) + len(tokens), remaining, terminal=False)
        result[name] = {
            "token_ids": start + tokens,
            "positions": list(range(len(start), len(start) + len(tokens))),
        }
    return result


def _usage(prompt, completion):
    if (
        type(prompt) is not int
        or prompt < 0
        or type(completion) is not int
        or not 0 <= completion <= MAX_TOKENS
    ):
        raise ValueError("Invalid greedy token usage")


def greedy_record(reply, op):
    """Discard assistant text, call IDs and malformed payloads. Keep only a parsed action."""
    _usage(reply.prompt_tokens, reply.completion_tokens)
    action = None
    if reply.completion_tokens:
        try:
            action = _parse(_chat_fields(reply.message), reply.finish_reason, op, "clarified")
        except (TypeError, ValueError):
            pass  # No format retry. Keep model failures in the paired denominator.
    return {
        "action": action,
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
    }


def greedy_outcome(record, env):
    """Re-execute on an isolated post-scan state. A requested check needs a receipt."""
    if not isinstance(record, dict) or set(record) != {
        "action",
        "prompt_tokens",
        "completion_tokens",
    }:
        raise ValueError("Invalid greedy record")
    generated = record["completion_tokens"]
    _usage(record["prompt_tokens"], generated)
    action = record["action"]
    if action is None:
        return "invalid"
    if not generated:
        raise ValueError("A saved tool call must consume tokens")
    validate_action(action, env._settings.op, tool_version="clarified")
    result = deepcopy(env).step(action, generated_tokens=generated, schema_validated=True)
    if result["done"]:
        if result["info"]["outcome"] in (Outcome.INVALID_ACTION, Outcome.FORMAT, Outcome.LIMIT):
            return "invalid"
        return "other"
    observation = result["observation"]
    if observation.get("error") or not observation.get("handle"):
        return "invalid"
    name = action["name"]
    if name == "get_metadata" and action["arguments"].get("source", "orders") != "orders":
        return "other"
    return name if name in TOOLS else "other"
