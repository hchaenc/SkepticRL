"""Reproduce logged environment actions locally. A held draft never informs the policy."""

from copy import copy

from ..env import OrdersEnv
from .behavior import behavior_flags


def replay(env: OrdersEnv, trace: list[dict], *, submit_draft: bool = False) -> dict:
    """Check the original observations or end the replay at the first held decision."""
    env.reset()
    if not trace or not trace[-1]["done"]:
        raise ValueError("Expected a complete episode")
    for event in trace:
        action = event["action"]
        tokens = event["generated_tokens"]
        if action["name"] == "review":
            draft = action["arguments"]["draft"]
            if submit_draft:
                return env.step(draft, generated_tokens=tokens, schema_validated=True)
            result = env.review(draft, generated_tokens=tokens)
        elif action["name"] == "format_error":
            result = env.reject_format(
                generated_tokens=tokens, retry=event["info"].get("outcome") != "format_error"
            )
        else:
            result = env.step(action, generated_tokens=tokens, schema_validated=True)
        if env.trace[-1] != event:
            raise ValueError("Trace differs from the frozen environment")
    return result


def episode_behavior(env: OrdersEnv) -> dict:
    """Evaluate a draft using only receipts that already existed when it was made."""
    trace = env.trace
    draft_success = None
    if any(e["action"]["name"] == "review" and not e["done"] for e in trace):
        # reset() replaces all mutable state on the copy, sharing only the original world.
        draft_success = replay(copy(env), trace, submit_draft=True)["info"]["success"]
    return behavior_flags(trace, draft_success=draft_success)
