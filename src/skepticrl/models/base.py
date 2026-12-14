"""Shared chat-completion protocol. Backends have no access to the environment."""

from dataclasses import dataclass
from typing import Protocol


class BackendError(RuntimeError):
    """An infrastructure failure. Leave the episode pending for a future retry."""


@dataclass(frozen=True)
class Completion:
    message: dict
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "tool_calls"


class Backend(Protocol):
    def generate(
        self, messages: list[dict], tools: list[dict], *, max_tokens: int, seed: int
    ) -> Completion: ...
