"""One epoch of supervision on the frozen Train split. Report counts, never transcripts."""

import json
from collections import Counter, defaultdict

from ..benchmark.store import digest, encode
from .coverage import BANDS, risk_band
from .freeze import DEFAULT_OUT, REPORT_SHA256, TOKENS
from .sft import load_plan
from .supervision import message_weights, supervision
from .token_export import CORPUS, _source


def _checked_calls(row, example, turns):
    """Recompute each label from the dialogue before the action and check both exports."""
    messages = example["messages"]
    task = json.loads(messages[1]["content"])
    if task["failure_rate"] != row["risk"] or row["risk_band"] != risk_band(row["risk"]):
        raise ValueError("Published risk differs from the SFT audit")
    history, tools, reasons = [], [], []
    for i in range(2, len(messages), 2):
        action = messages[i]["tool_calls"][0]["function"]
        tools.append(action["name"])
        reasons.append(supervision(task, row["lesson"], history, action))
        if i + 1 < len(messages):
            history.append({"action": action, **json.loads(messages[i + 1]["content"])})

    weights = message_weights(messages, reasons, include_weighted=True)
    if reasons != row["reasons"] or encode(example["loss"]) != encode(weights):
        raise ValueError("SFT route labels or message masks changed")
    expected = [{k: w[i] for k, w in weights.items()} for i in range(2, len(messages), 2)]
    if encode([t["loss"] for t in turns]) != encode(expected):
        raise ValueError("Token and dialogue masks disagree")

    first = next(i for i, name in enumerate(tools) if name not in ("query_orders", "merge"))
    if (
        tools[first] != row["route"]
        or bool(expected[first]["selective"]) != row["route_supervised"]
    ):
        raise ValueError("First route differs from the SFT audit")
    return tools, first


def _training_records(plan):
    """Verify the pinned source and link retained chats to the actual training schedule."""
    _source(CORPUS)
    indices = {i for g in plan.groups if g["epoch"] == 1 for i in g["indices"]}
    with (
        (CORPUS / "candidates.jsonl").open("rb") as audit,
        (CORPUS / "sft.jsonl").open("rb") as chats,
    ):
        accepted = (r for r in map(json.loads, audit) if r["selected"])
        for i, (row, raw) in enumerate(zip(accepted, chats, strict=True)):
            if row["example_index"] != i or row["example_sha256"] != digest(raw):
                raise ValueError("SFT candidate and dialogue disagree")
            if i in indices:
                yield row, *_checked_calls(row, json.loads(raw), plan.read(i))


def _risk_table(rows):
    """Endpoint subsets (1% and 80%) overlap their corresponding risk bands."""
    groups = {label: Counter() for label in (*BANDS, "1%", "80%")}
    for r in rows:
        groups[r["risk_band"]][r["route"]] += 1
        if r["risk"] in (0.01, 0.80):
            groups[f"{r['risk']:.0%}"][r["route"]] += 1
    return {
        label: {
            "n": counts.total(),
            "checks": counts.total() - counts["compute"],
            "first_actions": dict(counts),
        }
        for label, counts in groups.items()
    }


def _summarize(records):
    by_reason = defaultdict(Counter)
    by_reason["constrained_compute"]["compute"] = 0
    decisions = defaultdict(lambda: {"masked": Counter(), "supervised": Counter()})
    followups = Counter()
    discretionary, calibrated = [], []
    for row, tools, first in records:
        for i, (reason, tool) in enumerate(zip(row["reasons"], tools, strict=True)):
            by_reason[reason][tool] += 1
            if i > first and reason == "optional_route":
                followups[tool] += 1

        bucket = "supervised" if row["route_supervised"] else "masked"
        decisions[row["lesson"]][bucket][tools[first]] += 1
        if row["lesson"] == "standard" and not row["route_supervised"]:
            discretionary.append(row)
        if row["stream"] == "standard_calibrated":
            calibrated.append(row)

    calls = sum(c.total() for c in by_reason.values())
    first_decision = {
        lesson: {
            "n": sum(c.total() for c in masks.values()),
            **{k: dict(c) for k, c in masks.items()},
        }
        for lesson, masks in decisions.items()
    }
    return {
        "dialogues": sum(d["n"] for d in first_decision.values()),
        "full_turns": calls,
        "selective_turns": calls - by_reason["optional_route"].total(),
        "reasons": {k: {"n": c.total(), "tools": dict(c)} for k, c in by_reason.items()},
        "first_decision": first_decision,
        "optional_followups": dict(followups),
        "risk": {
            "standard_discretionary": _risk_table(discretionary),
            "standard_calibrated_all": _risk_table(calibrated),
        },
    }


def route_audit() -> dict:
    """Count training calls per epoch using the pinned corpus, schedule and token masks."""
    plan = load_plan(DEFAULT_OUT, TOKENS, "train")
    result = _summarize(_training_records(plan))
    expected = plan.report["partition"]["train"]
    if any(result[k] != expected[k] for k in ("dialogues", "full_turns", "selective_turns")):
        raise ValueError("Route totals differ from the frozen training partition")
    return {"schema": "sft-route-audit-v1", "protocol_sha256": REPORT_SHA256, **result}
