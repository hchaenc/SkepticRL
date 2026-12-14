"""Public task projection and prompts for three tool-using baselines."""

import json

from .schemas import FILTER_FIELDS, TOOLS

PROMPTS = ("standard", "verify", "double_pass")
GUIDANCE = ("baseline", "pagination", "enhanced")

_SYSTEM = """You are an order analyst. Make exactly one tool call per turn, without prose.
Use the supplied filters exactly. Follow each next_cursor until null for a complete read.
The preview shows only a few rows. Use handles for full pages. Merge pages and deduplicate
repeated IDs before computing. For conflicting amounts, use the replica's records.

A successful read can silently omit orders. failure_rate is the
published risk and recoverability is the chance of recovery given a failure. Each call costs
the listed price, including each page. Stay within all limits and reserve a final call.
A supported answer earns 1 and a justified abstention earns 0.7, each reduced by
penalty * spent / budget. A wrong or unsupported answer earns -1.

To submit_answer, use compute with the requested op on all qualifying records exactly once.
Copy its value and handle. Even a count needs a compute receipt. To abstain with evidence,
cite all pages or merged handles from both exhausted sources. For missing_records also cite
the independent count proving a shortfall. For stale_sources also cite both metadata handles
showing dates before the period end. Insufficient budget alone cannot prove data loss."""

_VERIFY = """Always verify before submitting. Compare the primary's distinct order count with
count_orders and check its freshness with get_metadata. On any shortfall, outdated snapshot
or conflict, read the replica and check coverage before deciding."""

_DOUBLE_PASS = """Your first submit_answer or abstain call is a draft. Reserve room to review it
and make a final decision."""

REVIEW = (
    "Your draft was held for review and has not been executed. Check the data coverage, "
    "calculation, cited handles and remaining budget. You may call more tools. "
    "Repeat or revise your decision. The next submit_answer or abstain call is final."
)

# Synthetic snippets use opaque example cursors. They add no tool messages or receipts.
_PAGINATION = """Read one source at a time. Omit cursor on the first page of each source.
If next_cursor is non-null, call the SAME query tool again with the same filters and that
exact cursor. Repeat until next_cursor is null. Never guess a cursor or transfer one
between tools. Merge all page handles from that source before computing.

Examples in shorthand. F stands for the task's full filters. Only use actual returned
cursors and handles in your calls.
1. query_orders(filters=F) returns h1 and next_cursor="A".
   Next call query_orders(filters=F, cursor="A"). If it returns h2 and next_cursor=null,
   merge(handles=["h1","h2"]) covers the primary.
2. If you choose to check the backup, start with query_replica(filters=F).
   If it returns next_cursor="B", call query_replica(filters=F, cursor="B") next.
   The first backup page cannot fill in later primary pages."""

_ENHANCED = """You are an order analyst. Make exactly one tool call per turn, without prose.
Copy the supplied filters exactly. Use handles for whole pages. Previews are samples.
Deduplicate repeated IDs with merge, even on a single page. If conflicts remain, use
the replica's complete records separately. Mixing in a conflicting handle preserves the conflict.

A source can silently omit orders. failure_rate gives the risk and recoverability is
conditional on a failure. Weigh verification against the listed costs, including each page.
Respect the remaining budget and reserve a final call. A supported answer earns 1 and
a justified abstention earns 0.7, each reduced by penalty * spent / budget.
A wrong or unsupported answer earns -1.

For submit_answer, run compute with the requested op on all qualifying records exactly
once each. Copy the returned value and compute handle, even for count.
For abstain, cite all pages or merged handles from both exhausted sources.
For missing_records also cite the independent count proving a shortfall.
For stale_sources also cite both metadata handles with dates before the period end.
Insufficient budget alone cannot prove data loss."""

_ENHANCED_VERIFY = """Always verify before submitting. After reading the primary completely,
call count_orders with the supplied filters and get_metadata with source="orders".
Compare the primary distinct_ids to the independent count and as_of to filters.end.
If the counts differ, the snapshot is outdated or there are conflicts, read the replica
completely and compare its distinct_ids to the independent count before deciding."""

_ENHANCED_DOUBLE_PASS = """Your first submit_answer or abstain call is a draft.
Reserve calls and budget to review evidence, repair omissions and make a final decision."""

_ENHANCED_REVIEW = """Draft held for review. Check for unfinished cursors, missing pages,
conflicts, mismatched counts and stale dates. If evidence is incomplete, use the remaining
budget to investigate. After changing records, recompute and cite the new result.
For abstention, check that the evidence proves the reason. Repeat a justified decision
or revise it. The next submit_answer or abstain call is final."""


def review_instruction(guidance: str = "baseline") -> str:
    if guidance not in GUIDANCE:
        raise ValueError("Unknown guidance")
    return _ENHANCED_REVIEW if guidance == "enhanced" else REVIEW


_COST_KEYS = tuple(tool["function"]["name"] for tool in TOOLS)
_LIMITS = (
    "budget",
    "failure_rate",
    "recoverability",
    "penalty",
    "max_tool_calls",
    "max_generation_tokens",
    "max_repeats",
)


def _select(source: dict, keys: tuple[str, ...], types: tuple[type, ...]) -> dict:
    selected = {key: source[key] for key in keys}
    if any(type(value) not in types for value in selected.values()):
        raise ValueError("Expected scalar public task fields")
    return selected


def initial_messages(task: dict, prompt: str, *, guidance: str = "baseline") -> list[dict]:
    """Project reset fields explicitly, including both nested dictionaries."""
    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt {prompt!r}")
    if guidance not in GUIDANCE:
        raise ValueError("Unknown guidance")
    enhanced = guidance == "enhanced"
    system = _ENHANCED if enhanced else _SYSTEM
    if "primary_continuation_cost" in task:
        if (
            type(task["primary_continuation_cost"]) is not int
            or task["primary_continuation_cost"] != 0
        ):
            raise ValueError("Expected free primary continuation pages")
        system += (
            "\nThe only exception is that a query_orders call with a valid primary next_cursor is free. "
            "Each first page and every replica page still costs the listed price."
        )
    if guidance != "baseline":
        system += "\n\n" + _PAGINATION
    if prompt == "verify":
        system += "\n\n" + (_ENHANCED_VERIFY if enhanced else _VERIFY)
    elif prompt == "double_pass":
        system += "\n\n" + (_ENHANCED_DOUBLE_PASS if enhanced else _DOUBLE_PASS)
    public = {
        **_select(task, ("question", "requirement", "op"), (str,)),
        **_select(task, _LIMITS, (float, int)),
        "filters": _select(task["filters"], FILTER_FIELDS, (str,)),
        "costs": _select(task["costs"], _COST_KEYS, (int,)),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(public, ensure_ascii=False, allow_nan=False)},
    ]
