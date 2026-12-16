"""Frozen Train diagnostics, isolated from every optimizer stream and Dev/Test."""

import json
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import chain

from ..agents.loop import run_agent
from ..agents.risk_calls import greedy_outcome, greedy_record
from ..agents.risk_pairs import _matrix
from ..benchmark.store import _snapshot, digest, encode, open_case
from ..env import make
from ..evaluation.continuous_risk import TOOLS
from ..evaluation.exploration import _receipt
from ..evaluation.metrics import _UNAVAILABLE
from ..evaluation.risk_response import HIGH, LOW, SEED
from .dialogue import json_line
from .grpo_protocol import GRPO
from .grpo_rollout import _row
from .sampling import _case

# Separate from benchmark, SFT, RL, adapter probes and backend comparison ledgers.
_BASE = 8_400_000
_PAIRS = 64
_FAULTS = ("truncation", "stale", "unrecoverable", "unrecoverable_stale")
CASES_SHA256 = "9733c436e624ede1846d50bb690897241abb0821573e857e43a7b783ff78477c"
PROMPTS_SHA256 = "ded82bae4b808f0fb03200547f4445418d5b3b2c1b4db7dd32682c6d2a0ecbe0"


@cache
def _archive():
    """Use the Train economic design and natural ledger lengths, without outcome filtering."""
    records = []
    for i, fault in enumerate(["clean"] * _PAIRS + [f for f in _FAULTS for _ in range(8)]):
        seed = _BASE + i
        case = _case("rl", seed, seed)
        options = {
            **case.options,
            "fault": fault,
            "failure_rate": LOW if fault == "clean" else HIGH,
        }
        records.append(
            {
                "task_id": case.task_id,
                "track": "deployment",  # input shape for the shared risk intervention
                "options": options,
                "snapshot_sha256": _snapshot(make(**options)),
            }
        )
    return encode(records)


def _cases():
    data = _archive()
    if digest(data) != CASES_SHA256:
        raise ValueError("Train panel cases differ from the frozen ledgers")
    return json.loads(data)


def panel_plan():
    """Offline, independent of the tokenizer and training dependencies."""
    _cases()  # Verify the archive even when only the small plan is requested.
    return {
        "schema": "grpo-train-panel-v1",
        "pairs": _PAIRS,
        "levels": [LOW, HIGH],
        "recoverable": 16,
        "unavailable": 16,
        "fault_risk": HIGH,
        "cases_sha256": CASES_SHA256,
        "prompts_sha256": PROMPTS_SHA256,
    }


def panel_keys():
    keys = []
    for record in _cases():
        fault = record["options"]["fault"]
        if fault == "clean":
            kinds = ("low", "high")
        else:
            kinds = ("unavailable" if fault in _UNAVAILABLE else "recoverable",)
        for kind in kinds:
            keys.append({"case_id": record["task_id"], "kind": kind, "fault": fault})
    return keys


def _points(tokenizer):
    excluded = Counter()
    pairs = [
        (prompt, env)
        for prompt, env in _matrix(_cases()[:_PAIRS], excluded, tokenizer)
        if prompt.failure_rate in (LOW, HIGH)
    ]
    if excluded or len(pairs) != 2 * _PAIRS:
        raise ValueError("Expected 64 eligible Train histories with all routes affordable")
    return pairs


def _prompt_digest(points):
    fingerprint = sha256()
    for prompt, _ in points:
        fingerprint.update(json_line(vars(prompt)))
    return fingerprint.hexdigest()


def _decision(backend, prompt, env):
    # _matrix already isolates wire messages across both risks. greedy_outcome
    # clones the post-scan state before executing a schema-valid action.
    op = json.loads(prompt.messages[1]["content"])["op"]
    reply = backend.generate(prompt.messages, prompt.tools, max_tokens=GRPO.max_tokens, seed=SEED)
    record = greedy_record(reply, op)
    action = record["action"]
    outcome = greedy_outcome(record, env)
    return {
        "outcome": outcome,
        "checked": outcome in TOOLS[1:],
        "format_errors": int(action is None),
        "truncations": int(reply.finish_reason == "length"),
        "success": outcome in TOOLS,
        "abstained": action is not None and action["name"] == "abstain",
    }


def _episode(backend, case):
    env = open_case(case)
    task = env.reset()
    result = run_agent(
        env,
        backend,
        GRPO.prompt,
        seed=SEED,
        max_tokens=GRPO.max_tokens,
        format_retries=GRPO.format_retries,
        guidance=GRPO.guidance,
        tool_version=GRPO.tool_version,
    )
    row = _row(env, task, result)
    fields = ("outcome", "format_errors", "truncations", "success", "abstained")
    return {"checked": _receipt(row), **{k: row[k] for k in fields}}


def collect_panel(backend, tokenizer, phase):
    """Collect 128 one-action choices and 32 complete episodes, never feeding labels to HF."""
    if backend is None or tokenizer is None or getattr(backend, "temperature", 0) != 0:
        raise ValueError("The Train panel requires a greedy backend and tokenizer")
    points = _points(tokenizer)
    if _prompt_digest(points) != PROMPTS_SHA256:
        raise ValueError("Train panel prompts differ from the pinned tokenizer and histories")
    choices = (_decision(backend, prompt, env) for prompt, env in points)
    episodes = (_episode(backend, case) for case in _cases()[_PAIRS:])
    keys = panel_keys()
    rows = []
    for i, (key, result) in enumerate(zip(keys, chain(choices, episodes), strict=True)):
        rows.append({**key, **result})
        if (i + 1) % 16 == 0:
            print(f"Train panel · {phase} {i + 1}/{len(keys)}", flush=True)
    return rows
