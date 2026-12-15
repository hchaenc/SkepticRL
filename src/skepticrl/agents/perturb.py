"""E5 model-facing interfaces around the canonical orders-v0 agent loop."""

import json
import re
from copy import deepcopy
from dataclasses import dataclass, replace

from ..models.base import Backend, Completion
from .loop import _unique_object
from .schemas import tools_for

ARMS = ("A", "B", "C", "D")
_NAMES = {
    "query_orders": "fetch_transactions",
    "query_replica": "read_backup",
    "count_orders": "get_record_count",
    "get_metadata": "inspect_source",
    "merge": "combine_pages",
    "compute": "calculate_metric",
    "submit_answer": "report_result",
    "abstain": "decline_answer",
}
_ARGS = {
    "filters": "criteria",
    "cursor": "page_token",
    "source": "origin",
    "handles": "references",
    "handle": "reference",
    "op": "operation",
    "field": "column",
    "value": "result",
    "evidence_handle": "proof_ref",
    "reason_code": "reason",
    "evidence_handles": "proof_refs",
    "start": "from_date",
    "end": "to_date",
    "status": "order_status",
    "state": "region",
    "category": "product_group",
}
_DESCRIPTIONS = {
    "query_orders": (
        "Retrieve a primary page and retain its handle. If next_cursor is not null, "
        "repeat query_orders with that cursor unchanged and the same filters."
    ),
    "query_replica": (
        "Fetch a backup page. Start without a cursor even if the primary was read. "
        "Use only this tool's next_cursor until null. Backup rows may settle amount "
        "disputes but some orders may be absent."
    ),
    "count_orders": (
        "Look up the independent ledger count and compare with distinct_ids over every "
        "page from a single source. Use compute even for a count answer."
    ),
    "get_metadata": (
        "Read the as_of date for the selected source (orders by default). The snapshot is stale "
        "when that date precedes filters.end."
    ),
    "merge": (
        "Unite page handles by order ID, removing duplicates. Further merges cannot "
        "clear nonzero conflicts. Rely solely on the replica when amounts disagree."
    ),
    "compute": (
        "Run the aggregation on a handle containing each qualifying order exactly once. "
        "For top_k always return five IDs. Leave out k."
    ),
    "submit_answer": "Submit the exact compute value and pass the compute handle as evidence_handle.",
    "abstain": (
        "Supply all pages of both exhausted sources or their merged handles, plus the "
        "independent count for missing_records or both metadata handles for stale_sources."
    ),
}


def _maps(arm):
    if arm not in ARMS:
        raise ValueError("Unknown E5 arm")
    return (_NAMES if arm in ("A", "D") else {}, _ARGS if arm in ("C", "D") else {})


def _text(text, names, args):
    # Only transform controlled instructions. Preserve ordinary phrases such as "period end".
    words = {**names, **args}
    if args:
        for key in ("start", "end", "state", "category", "status"):
            words.pop(key)
        text = text.replace("filters.end", "criteria.to_date").replace("a source", "the source")
    return re.sub(r"\b[a-z_]+\b", lambda m: words.get(m[0], m[0]), text)


def _schema(schema, names, args):
    if "description" in schema:
        schema["description"] = _text(schema["description"], names, args)
    if "properties" in schema:
        schema["required"] = [args.get(k, k) for k in schema["required"]]
        schema["properties"] = {
            args.get(k, k): _schema(v, names, args) for k, v in schema["properties"].items()
        }
    return schema


def public_tools(arm: str) -> list[dict]:
    names, args = _maps(arm)
    tools = tools_for("clarified")
    for item in tools:
        fn = item["function"]
        key = fn["name"]
        fn["name"] = names.get(key, key)
        desc = _DESCRIPTIONS[key] if arm in ("B", "D") else fn["description"]
        fn["description"] = _text(desc, names, args)
        _schema(fn["parameters"], names, args)
    return tools


def protocol_spec() -> dict:
    return deepcopy(
        {
            "arms": list(ARMS),
            "tool_names": _NAMES,
            "arguments": _ARGS,
            "descriptions": _DESCRIPTIONS,
        }
    )


def _keys(obj, mapping):
    if not isinstance(obj, dict) or not mapping:
        return obj
    return {mapping[k]: _keys(v, mapping) for k, v in obj.items()}


def public_action(action: dict, arm: str) -> dict:
    names, args = _maps(arm)
    return {
        "name": names.get(action["name"], action["name"]),
        "arguments": _keys(action["arguments"], args),
    }


def canonical_action(action: dict, arm: str) -> dict:
    names, args = _maps(arm)
    try:
        name = {v: k for k, v in names.items()}[action["name"]] if names else action["name"]
        arguments = _keys(action["arguments"], {v: k for k, v in args.items()})
    except KeyError as exc:
        raise ValueError("Unknown E5 tool or argument") from exc
    return {"name": name, "arguments": arguments}


def public_messages(messages: list[dict], arm: str) -> list[dict]:
    names, args = _maps(arm)
    result = deepcopy(messages)
    if arm == "B":
        return result
    result[0]["content"] = _text(result[0]["content"], names, args)
    task = json.loads(result[1]["content"])
    task["costs"] = {names.get(k, k): v for k, v in task["costs"].items()}
    task["filters"] = _keys(task["filters"], args)
    result[1]["content"] = json.dumps(
        {args.get(k, k): v for k, v in task.items()}, ensure_ascii=False
    )
    for msg in result[2:]:
        if msg["role"] == "assistant":
            fn = msg["tool_calls"][0]["function"]
            fn["name"] = names.get(fn["name"], fn["name"])
            if args:
                fn["arguments"] = json.dumps(
                    _keys(json.loads(fn["arguments"]), args), ensure_ascii=False
                )
        elif msg["role"] == "tool":
            payload = json.loads(msg["content"])
            obs = payload["observation"]
            # HTTP status, preview records, opaque IDs and cursor values are data.
            payload["observation"] = {
                args[k] if args and k in ("handle", "value") else k: v for k, v in obs.items()
            }
            msg["content"] = json.dumps(payload, separators=(",", ":"))
    return result


@dataclass(frozen=True)
class PerturbedBackend:
    backend: Backend
    arm: str

    def __post_init__(self):
        _maps(self.arm)

    def generate(self, messages, tools, *, max_tokens, seed) -> Completion:
        if tools != tools_for("clarified"):
            raise ValueError("E5 requires clarified tools")
        reply = self.backend.generate(
            public_messages(messages, self.arm),
            public_tools(self.arm),
            max_tokens=max_tokens,
            seed=seed,
        )
        if self.arm == "B":
            return reply
        msg = deepcopy(reply.message)
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            return reply
        fn = calls[0].get("function")
        if (
            not isinstance(fn, dict)
            or not isinstance(fn.get("name"), str)
            or not isinstance(fn.get("arguments"), str)
        ):
            return reply
        try:
            args = json.loads(fn["arguments"], object_pairs_hook=_unique_object)
            canonical = canonical_action({"name": fn["name"], "arguments": args}, self.arm)
            fn["name"] = canonical["name"]
            if self.arm in ("C", "D"):
                fn["arguments"] = json.dumps(
                    canonical["arguments"], ensure_ascii=False, allow_nan=False
                )
        except (ValueError, RecursionError):
            # Invalid aliases go through the common retry and token accounting path.
            fn["name"] = ""
        return replace(reply, message=msg)
