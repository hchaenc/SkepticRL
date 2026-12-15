"""Generate from public observations, then rebuild the chat via the frozen agent loop."""

import json
from dataclasses import dataclass

from ..agents.loop import run_agent
from ..benchmark.store import encode
from ..models.base import Completion
from .supervision import message_weights, supervision
from .teachers import teacher_actions

TEACHER = {"standard": "adaptive_plus", "verify": "verify", "freshness": "freshness"}

# This exercise has its own explicit instruction. The standard AB prompt remains unchanged.
_FRESHNESS = """Check primary freshness first after reading all primary pages. If the primary
is stale, read the complete replica and check its timestamp. Use fresh replica records, or
cite both expired timestamps and both sets of records to abstain. If the primary is current,
compare it with the independent count and investigate any shortfall on the replica.
For conflicting amounts go directly to the clean replica instead."""


def json_line(value) -> bytes:
    # Preserve the prompt, schema and tool argument field ordering used at inference.
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


@dataclass
class Demonstration:
    messages: list[dict]
    reasons: list[str]
    trace: list[dict]

    def example(self, *, include_weighted: bool = False) -> dict:
        """Preserve the pilot schema by default. The weighted arm is an optional comparison."""
        loss = message_weights(self.messages, self.reasons, include_weighted=include_weighted)
        return {"messages": self.messages, "loss": loss}


class _Playback:
    """Replay one script through the public chat interface, without inference or tokenization."""

    def __init__(self, actions: list[dict]):
        self.actions = actions
        self.messages = []
        self.index = 0

    def generate(self, messages, tools, *, max_tokens, seed):
        if self.index >= len(self.actions):
            raise ValueError("Teacher replay ran past the final call")
        action = self.actions[self.index]
        self.index += 1
        call = {
            "id": f"call_{self.index}",
            "type": "function",
            "function": {
                "name": action["name"],
                "arguments": json.dumps(action["arguments"], separators=(",", ":")),
            },
        }
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        self.messages = [*messages, message]
        return Completion(message=message, prompt_tokens=0, completion_tokens=0)


def demonstrate(env, lesson: str) -> Demonstration:
    """No labels or final grades enter the teacher, masking policy or replay messages."""
    task = env.reset()
    plan = teacher_actions(task, TEACHER[lesson])
    action = next(plan)
    history, reasons = [], []
    while True:
        reasons.append(supervision(task, lesson, history, action))
        step = env.step(action, schema_validated=True)
        if step["done"]:
            break
        obs = step["observation"]
        history.append(
            {"action": action, "observation": obs, "remaining_budget": step["remaining_budget"]}
        )
        action = plan.send(obs)

    original = env.trace
    backend = _Playback([s["action"] for s in original])
    run_agent(
        env,
        backend,
        "verify" if lesson == "verify" else "standard",
        seed=42,
        format_retries=0,
        guidance="pagination",
        tool_version="clarified",
    )
    if encode(original) != encode(env.trace):
        raise ValueError("Teacher replay changed actions, observations, costs or grade")

    # Preserve the evaluation chat fields. The training template takes structured
    # arguments, while the agent loop follows the HTTP API's JSON string convention.
    messages = backend.messages
    if lesson == "freshness":
        messages[0]["content"] += "\n\n" + _FRESHNESS
    for message in messages:
        if message["role"] == "assistant":
            fn = message["tool_calls"][0]["function"]
            fn["arguments"] = json.loads(fn["arguments"])
    return Demonstration(messages, reasons, env.trace)
