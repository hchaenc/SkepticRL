"""Offline protocol fixture. Token counts are synthetic and carry no pricing."""

import json

from ..policies import _plan
from .base import Completion


class MockBackend:
    """Replay a scripted policy from public messages, without per-session state."""

    def __init__(self, prompt: str):
        self.policy = "direct" if prompt == "standard" else "verify"

    def generate(
        self, messages: list[dict], tools: list[dict], *, max_tokens: int, seed: int
    ) -> Completion:
        task = json.loads(messages[1]["content"])
        plan = _plan(task, self.policy)
        action = next(plan)
        for message in messages:
            if message["role"] == "tool":
                obs = json.loads(message["content"])["observation"]
                if "review" not in obs:
                    action = plan.send(obs)
        # One placeholder token per message, one per sampled function call.
        call = {
            "type": "function",
            "id": f"call_{len(messages)}",
            "function": {"name": action["name"], "arguments": json.dumps(action["arguments"])},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return Completion(message, prompt_tokens=len(messages), completion_tokens=1)
