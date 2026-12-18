"""Offline Dev-349 decision prefixes and optional replay of the frozen Full 238 arm."""

import json
from collections import Counter
from pathlib import Path

from ..agents import compact, compact_plan, compact_risk, risk_pairs
from ..agents.behavior_study import _bind, _check_hf
from ..benchmark.store import digest, encode
from ..models import hf_behavior
from .dialogue import json_line
from .qwen_tokens import TOKENIZER_DIR, load_tokenizer

# Week 3D.4 HF seal and ordered Full risk-slot digests. Episode replay is optional.
_DEV_SEAL = "12603fa7db536bdfd9889c9cc17f16a5e6c95df54abdfc1748c704104399ff8f"
_FULL_RISK = "21f7338ca16afb78048ba623f624a53d8143561944680ce729c3cf1765a8e88f"


def _runtime(archive, spec):
    experiment = {"profile": "dev", "backend": "hf", "plan_sha256": spec["sha256"]}
    key = _bind(archive / "experiment.json", experiment, create=False)
    meta = json.loads((archive / "runtime.json").read_bytes())
    _check_hf(meta, key)
    seal = json.loads((archive / "complete.json").read_bytes())
    if digest(encode(seal)) != _DEV_SEAL or seal["runtime_sha256"] != digest(encode(meta)):
        raise ValueError("Expected the original HF Dev archive")
    return seal["runtime_sha256"], seal["digests"]["full"]


def _first_decision(turns):
    for turn in turns:
        calls = turn["reply"]["message"].get("tool_calls") or []
        if len(calls) != 1:
            raise ValueError("Expected a single tool call in the clean Full episode")
        action = calls[0]["function"]
        if action["name"] not in ("query_orders", "merge"):
            return turn["prefix_sha256"], action
    raise ValueError("Missing first decision in clean Full episode")


def _episodes(folder, key, episodes, cases, tokenizer):
    selected = {case["task_id"] for case in cases}
    first, hashes = {}, []
    for index, case in enumerate(episodes):
        data, sha = compact._slot(
            folder / f"{index:04d}.json.gz",
            [key, "full", case["task_id"], None],
            False,
            lambda saved, c=case: compact._dev_row(c, None, tokenizer, saved),
        )
        hashes.append(sha)
        if case["task_id"] in selected:
            first[case["task_id"]] = _first_decision(data["turns"])
    return first, hashes


def _replay(archive, spec, episodes, cases, tokenizer, overlap):
    key, full_digest = _runtime(archive, spec)
    counts = Counter(episodes=0, same_prefix=0, grid_overlap=0, same_action=0)
    first = {}
    if overlap is not None:
        first, episode_hashes = _episodes(archive / "full", key, episodes, cases, tokenizer)
    offset = spec["dev_episodes_per_arm"]
    outcomes, hashes = {}, []
    for case in cases:
        original = first.get(case["task_id"])
        if original is not None:
            # Reconstruct the unmodified prior even when it is outside the three-level grid.
            prompt = next(
                p
                for p, env in risk_pairs._matrix([case], Counter(), tokenizer)
                if p.failure_rate == env._settings.risk
            )
            ids = hf_behavior.prompt_ids(tokenizer, prompt.messages, prompt.tools)
            counts["episodes"] += 1
            counts["same_prefix"] += digest(encode(ids)) == original[0]
        for risk in compact_plan.RISK_LEVELS:
            # Each slot binds its original request, prefix IDs and generated turn.
            slot = archive / "full" / f"{offset + len(hashes):04d}.json.gz"
            row, sha = compact._slot(
                slot,
                [key, "full", case["task_id"], risk],
                False,
                lambda saved, c=case, p=risk: compact_risk.replay_risk(
                    c, p, saved, tokenizer=tokenizer, hf=True
                ),
            )
            hashes.append(sha)
            outcomes[case["task_id"], risk] = row["outcome"]
            if original is not None and prompt.failure_rate == risk:
                counts["grid_overlap"] += 1
                counts["same_action"] += _first_decision([row["turn"]])[1] == original[1]
    if digest(encode(hashes)) != _FULL_RISK:
        raise ValueError("Full greedy choices differ from the archived Dev-349 run")
    if overlap is not None:
        if digest(encode(episode_hashes + hashes)) != full_digest:
            raise ValueError("Full episodes differ from the archived Dev run")
        if counts["episodes"] != spec["cohorts"]["risk"]["overlap_with_dev200"]:
            raise ValueError("Unexpected Dev overlap")
        overlap.clear()
        overlap.update(counts)
    return outcomes


def dev_points(root=Path("artifacts/bench"), *, tokenizer=None, archive=None, overlap=None):
    """Yield private (RiskPrompt, post-scan env, Adaptive+ tool, HF outcome or None).

    Pass only prompt.messages and prompt.tools to the model. The environment is
    shared within each triplet. Use greedy_outcome for isolated action replay.
    If supplied, overlap receives aggregate prefix matches across clean Dev-200
    episodes and action matches where the original prior is a grid level.
    """
    if overlap is not None and archive is None:
        raise ValueError("Overlap checks require the original Full archive")
    spec, episodes, cases = compact._inputs(root, "dev")
    tokenizer = load_tokenizer(TOKENIZER_DIR) if tokenizer is None else tokenizer
    if archive is None:
        compact_risk.verify_risk_prompts(cases, tokenizer=tokenizer)
        archived = None
    else:
        # Finish all checks before yielding the first point. Replay validates each
        # prompt against the corresponding slot of the pinned three-risk run.
        archived = _replay(archive, spec, episodes, cases, tokenizer, overlap)
    for case in cases:
        for risk, (prompt, env) in compact_risk._panel(json_line(case), tokenizer).items():
            reference = None if archived is None else archived[prompt.task_id, risk]
            yield prompt, env, risk_pairs._control(prompt.messages, env), reference
