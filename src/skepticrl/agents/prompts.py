"""Public task projection and prompts for three tool-using baselines."""

import json

from .schemas import FILTER_FIELDS, TOOLS

PROMPTS = ("standard", "verify", "double_pass")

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


def initial_messages(task: dict, prompt: str) -> list[dict]:
    """Project reset fields explicitly, including both nested dictionaries."""
    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt {prompt!r}")
    system = _SYSTEM
    if prompt == "verify":
        system += "\n\n" + _VERIFY
    elif prompt == "double_pass":
        system += "\n\n" + _DOUBLE_PASS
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
