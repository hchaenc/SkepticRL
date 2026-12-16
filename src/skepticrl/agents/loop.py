"""Chat Completions agent loop with a single shared orders-v0 episode."""

import json
from time import perf_counter

from ..models.base import Backend, BackendError
from .prompts import PROMPTS, initial_messages, review_instruction
from .protocol import FORMAT_RETRIES, MAX_TOKENS, validate_format_retries
from .schemas import tools_for, validate_action

RETRY_INSTRUCTION = (
    "Invalid format. No tool ran. Retry with exactly one function call and valid JSON "
    "arguments matching its schema. Do not include prose."
)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON argument key")
    return obj


def _parse(message: dict, finish_reason: str, op: str, tool_version: str) -> dict:
    """Validate public syntax before executing a tool or intercepting a draft."""
    if finish_reason not in ("tool_calls", "stop"):
        raise ValueError("Incomplete generation")
    if message["role"] != "assistant":
        raise ValueError("Expected an assistant message")
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("Expected exactly one tool call")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function":
        raise ValueError("Expected a function call")
    if not isinstance(call.get("id"), str) or not call["id"]:
        raise ValueError("Missing tool call ID")
    fn = call.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
        raise TypeError("Missing function name")
    if not isinstance(fn.get("arguments"), str):
        raise TypeError("Expected JSON-encoded arguments")
    try:
        args = json.loads(fn["arguments"], object_pairs_hook=_unique_object)
        json.dumps(args, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON arguments") from None
    action = {"name": fn["name"], "arguments": args}
    validate_action(action, op, tool_version=tool_version)
    return action


def _chat_fields(raw: dict) -> dict:
    # Never echo arbitrary backend fields or serialization exceptions into a prompt.
    if not isinstance(raw, dict):
        raise TypeError("Expected an assistant message")
    message = {
        "role": raw.get("role", "assistant"),
        "content": raw.get("content"),
        "tool_calls": raw.get("tool_calls"),
    }
    try:
        json.dumps(message, allow_nan=False, ensure_ascii=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Malformed assistant response") from None
    return message


def run_agent(
    env,
    backend: Backend,
    prompt: str,
    *,
    seed: int,
    max_tokens: int = MAX_TOKENS,
    format_retries: int = FORMAT_RETRIES,
    guidance: str = "baseline",
    tool_version: str = "baseline",
) -> dict:
    """Run one episode with a shared repair allowance. Transport errors propagate."""
    steps = agent_turns(
        env,
        prompt,
        max_tokens=max_tokens,
        format_retries=format_retries,
        guidance=guidance,
        tool_version=tool_version,
    )
    messages, tools, allowance = next(steps)
    while True:
        start = perf_counter()
        reply = backend.generate(messages, tools, max_tokens=allowance, seed=seed)
        try:
            messages, tools, allowance = steps.send((reply, (perf_counter() - start) * 1000))
        except StopIteration as end:
            return end.value


def agent_turns(env, prompt, *, max_tokens, format_retries, guidance, tool_version):
    """Yield each public request and accept (completion, latency_ms) until terminal.

    Both individual inference and the training scheduler drive this state machine.
    Each instance owns its environment, generated-token budget and repair history.
    """
    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt: {prompt}")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    validate_format_retries(format_retries)
    task = env.reset()
    messages = initial_messages(task, prompt, guidance=guidance)
    tools = tools_for(tool_version)
    turns = []
    prompt_tokens = completion_tokens = errors = retries = 0
    passes = 1
    while True:
        allowance = min(max_tokens, task["max_generation_tokens"] - completion_tokens)
        reply, latency = yield messages, tools, allowance
        if any(type(n) is not int or n < 0 for n in (reply.prompt_tokens, reply.completion_tokens)):
            raise BackendError("Invalid backend token usage")
        prompt_tokens += reply.prompt_tokens
        completion_tokens += reply.completion_tokens
        error = None
        message = {}
        draft = False
        try:
            message = _chat_fields(reply.message)
            action = _parse(message, reply.finish_reason, task["op"], tool_version)
        except (ValueError, TypeError) as exc:
            action = {}
            error = str(exc)
            errors += 1
            result = env.reject_format(
                generated_tokens=reply.completion_tokens, retry=retries < format_retries
            )
        else:
            draft = (
                prompt == "double_pass"
                and passes == 1
                and action["name"] in ("submit_answer", "abstain")
            )
            if draft:
                result = env.review(action, generated_tokens=reply.completion_tokens)
            else:
                result = env.step(
                    action, generated_tokens=reply.completion_tokens, schema_validated=True
                )
        turns.append(
            {
                "pass": passes,
                "action": action,
                "draft": draft,
                "message": message,
                "finish_reason": reply.finish_reason,
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "latency_ms": latency,
                "format_error": error,
            }
        )
        if result["done"]:
            break

        remaining = {
            "remaining_budget": result["remaining_budget"],
            "remaining_calls": task["max_tool_calls"] - len(turns),
            "remaining_tokens": task["max_generation_tokens"] - completion_tokens,
        }
        if error is not None:
            # A rejected message may have no usable call ID. Keep it out of chat history
            # and never invent a tool response or replay malformed calls to the server.
            retries += 1
            feedback = {
                "instruction": RETRY_INSTRUCTION,
                "reason": error,
                "further_retries": format_retries - retries,
                **remaining,
            }
            messages = [*messages, {"role": "user", "content": json.dumps(feedback)}]
            continue
        if draft:
            passes = 2
        feedback = {
            "observation": (
                {"review": review_instruction(guidance)} if draft else result["observation"]
            ),
            **remaining,
        }
        tool = {
            "role": "tool",
            "tool_call_id": message["tool_calls"][0]["id"],
            "content": json.dumps(feedback, separators=(",", ":")),
        }
        messages = [*messages, message, tool]

    return {
        "final": result,
        "turns": turns,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "passes": passes,
        "format_errors": errors,
        "format_retries": retries,
        "first_attempt_valid": turns[0]["format_error"] is None,
        "format_recovered": errors > 0 and turns[-1]["format_error"] is None,
        "truncations": sum(turn["finish_reason"] == "length" for turn in turns),
    }
