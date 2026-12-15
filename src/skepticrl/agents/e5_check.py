"""Replay identical public decisions through Standard AB and each E5 interface on CPU."""

import json
from collections import Counter

from ..benchmark.store import encode
from ..env import make
from ..scenario import OPS
from ..training.dialogue import _Playback, demonstrate
from .loop import run_agent
from .perturb import ARMS, PerturbedBackend, public_action, public_messages, public_tools
from .schemas import tools_for

# Independent synthetic fixtures, outside all benchmark and training seed ranges.
_FAULTS = (
    "clean",
    "truncation",
    "stale",
    "duplicates",
    "conflict",
    "unrecoverable",
    "unrecoverable_stale",
)


def _history(messages):
    """Ignore harmless whitespace when comparing reserialized tool arguments."""
    result = []
    for message in messages:
        if message["role"] == "assistant":
            (call,) = message["tool_calls"]
            fn = call["function"]
            fn = {**fn, "arguments": json.loads(fn["arguments"])}
            message = {**message, "tool_calls": [{**call, "function": fn}]}
        result.append(message)
    return encode(result)


class _Probe(_Playback):
    def __init__(self, actions, arm, baseline):
        super().__init__(actions)
        self.tools = public_tools(arm) if arm else tools_for("clarified")
        self.arm = arm
        self.baseline = baseline

    def generate(self, messages, tools, *, max_tokens, seed):
        if tools != self.tools:
            raise ValueError("E5 dispatched an unexpected tool schema")
        if self.arm:
            expected = public_messages(self.baseline[: 2 + 2 * self.index], self.arm)
            if _history(messages) != _history(expected):
                raise ValueError("E5 public chat history changed")
        return super().generate(messages, tools, max_tokens=max_tokens, seed=seed)


def check_equivalence() -> dict:
    """Require exact environment traces, including all receipts, costs and terminal grades."""
    counts, proofs = Counter(), Counter()
    operations = set()
    for i, fault in enumerate(_FAULTS):
        env = make(seed=810_000 + i, op=OPS[i % len(OPS)], fault=fault, visible=160, missing=20)
        trace = demonstrate(env, "freshness").trace
        if not trace[-1]["info"]["success"]:
            raise ValueError("E5 reference policy failed")
        expected = encode(trace)
        actions = [step["action"] for step in trace]
        for action in actions:
            name, args = action["name"], action["arguments"]
            counts[name] += 1
            if name == "abstain":
                proofs[args["reason_code"]] += 1
            if name == "compute":
                operations.add(args["op"])
        baseline = []
        for arm in (None, *ARMS):
            wire = [public_action(a, arm) for a in actions] if arm else actions
            probe = _Probe(wire, arm, baseline)
            backend = PerturbedBackend(probe, arm) if arm else probe
            result = run_agent(
                env, backend, "standard", seed=42, guidance="pagination", tool_version="clarified"
            )
            if result["format_errors"] or encode(env.trace) != expected:
                raise ValueError(f"E5 replay mismatch for {arm or 'baseline'} on {fault}")
            if not arm:
                baseline = probe.messages

    if set(counts) != {t["function"]["name"] for t in tools_for("clarified")} or (
        operations != set(OPS) or set(proofs) != {"missing_records", "stale_sources"}
    ):
        raise ValueError("E5 replay missed a required tool, operation or proof")
    return {
        "fixtures": len(_FAULTS),
        "arms": ["baseline", *ARMS],
        "calls_per_arm": counts.total(),
        "tools_per_arm": dict(counts),
        "operations": sorted(operations),
        "proofs_per_arm": dict(proofs),
    }
