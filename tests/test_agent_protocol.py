"""Exercise the real vLLM wire format and agent loop entirely in memory."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from skepticrl import make_triplet
from skepticrl.agents.loop import run_agent
from skepticrl.agents.prompts import REVIEW
from skepticrl.agents.schemas import TOOLS
from skepticrl.models import vllm
from skepticrl.models.mock import MockBackend


@pytest.mark.parametrize("prompt", ["verify", "double_pass"])
def test_vllm_hidden_triplet(monkeypatch, prompt):
    server = MockBackend(prompt)
    requests = []

    class MemoryConnection:
        def __init__(self, host, port, timeout):
            assert host == "memory.invalid"

        def request(self, method, path, *, body, headers):
            assert (method, path) == ("POST", "/v1/chat/completions")
            assert headers["Content-Type"] == "application/json"
            payload = json.loads(body)
            requests.append(payload)
            assert not {"fault", "answer", "task_id", "group_id", "split", "info"} & payload.keys()
            assert payload["model"] == "test-model" and payload["tools"] == TOOLS
            assert payload["seed"] == 7 and payload["tool_choice"] == "auto"
            assert payload["max_tokens"] == 12 - (len(requests) - 1)
            reply = server.generate(
                payload["messages"], payload["tools"], max_tokens=payload["max_tokens"], seed=7
            )
            self.body = json.dumps(
                {
                    "choices": [{"message": reply.message, "finish_reason": reply.finish_reason}],
                    "usage": {
                        "prompt_tokens": reply.prompt_tokens,
                        "completion_tokens": reply.completion_tokens,
                    },
                }
            ).encode()

        def getresponse(self):
            return nullcontext(SimpleNamespace(status=200, read=lambda: self.body))

        def close(self):
            pass

    monkeypatch.setattr(vllm, "HTTPConnection", MemoryConnection)
    backend = vllm.VLLMBackend(base_url="http://memory.invalid/v1", model="test-model")
    group = make_triplet(seed=49081, visible=100, missing=20, op="top_k", max_generation_tokens=12)
    outcomes = ("correct_answer", "correct_answer", "correct_abstention")
    prefixes = []
    for env, outcome in zip(group, outcomes, strict=True):
        requests.clear()
        task = env.reset()
        result = run_agent(env, backend, prompt, seed=7)
        assert result["final"]["info"]["outcome"] == outcome
        assert result["passes"] == (2 if prompt == "double_pass" else 1)
        assert result["completion_tokens"] == len(requests) == len(env.trace)
        assert sum(step["generated_tokens"] for step in env.trace) == len(requests)
        assert result["prompt_tokens"] == sum(len(r["messages"]) for r in requests)
        assert json.loads(requests[0]["messages"][1]["content"]) == task
        prefixes.append(requests[:2])  # Initial request and entire one-page primary read.
        for i, request in enumerate(requests[1:], 1):
            assert request["messages"][:-2] == requests[i - 1]["messages"]
            assistant, tool = request["messages"][-2:]
            assert tool["tool_call_id"] == assistant["tool_calls"][0]["id"]
            previous = env.trace[i - 1]
            draft = previous["action"]["name"] == "review"
            assert json.loads(tool["content"]) == {
                "observation": {"review": REVIEW} if draft else previous["observation"],
                "remaining_budget": previous["remaining_budget"],
                "remaining_calls": task["max_tool_calls"] - i,
                "remaining_tokens": task["max_generation_tokens"] - i,
            }
    assert prefixes[0] == prefixes[1] == prefixes[2]
