"""Three-risk, one-step diagnostic on the frozen clean Dev histories."""

import json
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from random import Random

from ..benchmark.store import digest, encode
from ..evaluation.continuous_risk import TOOLS
from ..evaluation.metrics import _interval
from ..evaluation.risk_response import HIGH, LOW, RESAMPLES, SEED
from ..training.dialogue import json_line
from ..training.qwen_tokens import TOKENIZER_DIR, load_tokenizer
from .behavior_archive import _Tape
from .compact_plan import RISK_LEVELS, RISK_PROMPTS_SHA256
from .risk_calls import greedy_outcome, greedy_record
from .risk_pairs import _AB, _matrix


@lru_cache(maxsize=1)
def _tokenizer(root):
    return load_tokenizer(root)


@lru_cache(maxsize=1)
def _panel(case_bytes, tokenizer):
    # Share just this task's forced primary scan. The backend gets copies of the
    # wire messages, and greedy_outcome executes against a copy of the environment.
    rows = {
        prompt.failure_rate: (prompt, env)
        for prompt, env in _matrix([json.loads(case_bytes)], Counter(), tokenizer)
        if prompt.failure_rate in RISK_LEVELS
    }
    if tuple(rows) != RISK_LEVELS:
        raise ValueError("Expected an eligible clean deployment case")
    return rows


def verify_risk_prompts(cases, *, tokenizer=None):
    """Check the ordered three-level subset before collection or offline replay."""
    if tokenizer is None:
        tokenizer = _tokenizer(TOKENIZER_DIR)
    fingerprint = sha256()
    for case in cases:
        for prompt, _ in _panel(json_line(case), tokenizer).values():
            fingerprint.update(json_line(vars(prompt)))
    if fingerprint.hexdigest() != RISK_PROMPTS_SHA256:
        raise ValueError("Compact risk prompts differ from the frozen Dev histories")
    return fingerprint.hexdigest()


def _decision(case, risk, tokenizer, tape):
    if risk not in RISK_LEVELS:
        raise ValueError("Unexpected compact risk level")
    prompt, env = _panel(json_line(case), tokenizer)[risk]
    reply = tape.generate(
        deepcopy(prompt.messages), deepcopy(prompt.tools), max_tokens=_AB.max_tokens, seed=_AB.seed
    )
    record = greedy_record(reply, json.loads(prompt.messages[1]["content"])["op"])
    outcome = greedy_outcome(record, env)
    return {
        "task_id": prompt.task_id,
        "failure_rate": risk,
        "prompt_sha256": digest(json_line(vars(prompt))),
        "turn": tape.records[0],
        "outcome": outcome,
        "checked": outcome in TOOLS[1:],
    }


def risk_row(case, risk, backend, *, tokenizer=None, hf=None):
    """Generate exactly once. A malformed or truncated choice stays in the denominator."""
    if backend is None or getattr(backend, "temperature", 0) != 0:
        raise ValueError("Compact risk requires a greedy backend")
    if hf is None:
        hf = hasattr(backend, "last_raw")
    if tokenizer is None:
        tokenizer = getattr(getattr(backend, "session", None), "tokenizer", None)
    if tokenizer is None:
        tokenizer = _tokenizer(TOKENIZER_DIR)
    tape = _Tape(backend, [], tokenizer if hf else None)
    return _decision(case, risk, tokenizer, tape)


def replay_risk(case, risk, row, *, tokenizer=None, hf=None):
    """Rebuild the prompt, validate the turn and re-execute its action without inference."""
    if tokenizer is None:
        tokenizer = _tokenizer(TOKENIZER_DIR)
    try:
        turn = row["turn"]
        if hf is None:
            hf = "raw" in turn
        tape = _Tape(None, [turn], tokenizer if hf else None)
        expected = _decision(case, risk, tokenizer, tape)
        if encode(row) != encode(expected):
            raise ValueError("Compact risk replay mismatch")
        return expected
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid compact risk row") from exc


def risk_summary(rows):
    """Aggregate one arm in manifest order, resampling tasks with all three risks intact."""
    panel = {}
    counts = {risk: Counter() for risk in RISK_LEVELS}
    for row in rows:
        key, risk, outcome = row["task_id"], row["failure_rate"], row["outcome"]
        if (
            risk not in counts
            or outcome not in (*TOOLS, "invalid", "other")
            or row["checked"] is not (outcome in TOOLS[1:])
        ):
            raise ValueError("Invalid compact risk decision")
        group = panel.setdefault(key, {})
        if risk in group:
            raise ValueError("Duplicate compact risk decision")
        group[risk] = row["checked"]
        counts[risk][outcome] += 1
    n = len(panel)
    if not n or any(len(group) != len(RISK_LEVELS) for group in panel.values()):
        raise ValueError("Incomplete compact risk panel")
    by_risk = []
    for risk, actions in counts.items():
        checked = sum(group[risk] for group in panel.values())
        by_risk.append(
            {
                "failure_rate": risk,
                "checked": checked,
                "rate": checked / n,
                "counts": dict(actions),
            }
        )
    # Preserve the original paired_response draws. The middle level is descriptive.
    delta = [group[HIGH] - group[LOW] for group in panel.values()]
    rng = Random(SEED)
    samples = [sum(rng.choices(delta, k=n)) / n for _ in range(RESAMPLES)]
    return {
        "tasks": n,
        "by_risk": by_risk,
        "high_only": delta.count(1),
        "low_only": delta.count(-1),
        "high_minus_low": sum(delta) / n,
        "ci95": _interval(samples),
    }
