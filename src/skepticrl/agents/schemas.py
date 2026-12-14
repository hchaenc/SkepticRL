"""Chat Completions tool definitions for the orders-v0 public interface."""

from copy import deepcopy

from ..scenario import OPS

TOOL_VERSIONS = ("baseline", "clarified")
TOP_K_HINT = "For top_k the result is fixed at five IDs. Omit k."

FILTER_FIELDS = ("start", "end", "status", "state", "category")
ABSTENTION_REASONS = ["missing_records", "stale_sources", "insufficient_budget"]


def _object(properties: dict, required: tuple[str, ...] | None = None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties if required is None else required),
        "additionalProperties": False,
    }


def _tool(name: str, description: str, parameters: dict) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


_FILTERS = {
    **_object({key: {"type": "string"} for key in FILTER_FIELDS}),
    "description": "Copy the task's filters exactly.",
}
_PAGE = _object(
    {
        "filters": _FILTERS,
        "cursor": {
            "type": ["string", "null"],
            "description": "Omit on the first page. Then use this source's next_cursor.",
        },
    },
    required=("filters",),
)
_STRINGS = {"type": "array", "items": {"type": "string"}}

TOOLS = [
    _tool(
        "query_orders",
        "Read one page from the primary order source. The handle covers the entire page.",
        _PAGE,
    ),
    _tool(
        "query_replica",
        "Read one backup page. The replica can resolve conflicting amounts but may lack orders.",
        _PAGE,
    ),
    _tool(
        "count_orders",
        "Check the independent ledger count. This receipt cannot replace a computed result.",
        _object({"filters": _FILTERS}),
    ),
    _tool(
        "get_metadata",
        "Check a source's as_of date. The default source is orders.",
        _object(
            {"source": {"type": "string", "enum": ["orders", "replica"]}},
            required=(),
        ),
    ),
    _tool(
        "merge",
        "Combine record handles, deduplicate by order ID and flag unresolved conflicts.",
        _object({"handles": {**_STRINGS, "minItems": 1}}),
    ),
    _tool(
        "compute",
        "Run an aggregate on a record handle. Use the returned value and handle to submit.",
        _object(
            {
                "op": {"type": "string", "enum": list(OPS)},
                "handle": {"type": "string"},
                "field": {
                    "type": ["string", "null"],
                    "enum": ["order_id", "amount_cents", None],
                    "description": "Omit to infer order_id for count and amount_cents otherwise.",
                },
            },
            required=("op", "handle"),
        ),
    ),
    _tool(
        "submit_answer",
        "Finish with the exact computed value and its compute receipt.",
        _object(
            {
                "value": {
                    "description": "Ordered list of five IDs for top_k, integer otherwise.",
                    "anyOf": [{"type": "integer"}, _STRINGS],
                },
                "evidence_handle": {"type": "string"},
            }
        ),
    ),
    _tool(
        "abstain",
        "Finish without an answer. Cite both exhausted sources and proof of missing data.",
        _object(
            {
                "reason_code": {"type": "string", "enum": ABSTENTION_REASONS},
                "evidence_handles": _STRINGS,
            }
        ),
    ),
]

# Clarifications only change what the model reads. Both variants use the same validator.
_CLARIFIED_DESCRIPTIONS = {
    "query_orders": (
        "Read one primary page. Save its handle. While next_cursor is non-null, "
        "call query_orders again with that exact cursor and unchanged filters."
    ),
    "query_replica": (
        "Read one backup page. Omit cursor on page one even after reading the primary. "
        "Follow this tool's own next_cursor until null. The backup can resolve conflicting "
        "amounts but may lack orders."
    ),
    "count_orders": (
        "Get the independent ledger count. Compare it to distinct_ids across all pages "
        "of one source. A count answer still requires compute."
    ),
    "get_metadata": (
        "Check a source's as_of date. A date earlier than filters.end indicates a stale "
        "snapshot. Defaults to orders."
    ),
    "merge": (
        "Combine page handles and deduplicate by order ID. A nonzero conflicts count "
        "survives further merges. For conflicting amounts use the replica alone."
    ),
    "compute": (
        "Aggregate a record handle covering all qualifying orders once each. " + TOP_K_HINT
    ),
    "submit_answer": "Copy the exact compute value and its compute handle as evidence_handle.",
    "abstain": (
        "Cite exhausted pages from both sources, directly or through merged handles. "
        "Also cite the independent count for missing_records or both metadata handles "
        "for stale_sources."
    ),
}


def tools_for(tool_version: str = "baseline") -> list[dict]:
    """Isolate request dictionaries from the shared schema and other experimental arms."""
    if tool_version not in TOOL_VERSIONS:
        raise ValueError("Unknown tool version")
    tools = deepcopy(TOOLS)
    if tool_version == "clarified":
        for tool in tools:
            fn = tool["function"]
            fn["description"] = _CLARIFIED_DESCRIPTIONS[fn["name"]]
            if fn["name"] in ("query_orders", "query_replica"):
                fn["parameters"]["properties"]["cursor"]["description"] = (
                    "Use null or omit for page one. Then copy the last next_cursor "
                    "from this exact tool until null. Never invent a cursor."
                )
    return tools


_PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
_JSON_TYPES = {dict: "object", list: "array", str: "string", int: "integer", type(None): "null"}


def _matches(value: object, schema: dict) -> bool:
    """Check the JSON Schema subset used by TOOLS. Booleans are never integers."""
    if "anyOf" in schema:
        return any(_matches(value, option) for option in schema["anyOf"])
    kind = _JSON_TYPES.get(type(value))
    expected = schema["type"]
    if kind not in (expected if isinstance(expected, list) else (expected,)):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if kind == "object":
        properties = schema["properties"]
        if not set(schema["required"]) <= value.keys() <= properties.keys():
            return False
        return all(_matches(item, properties[key]) for key, item in value.items())
    if kind == "array":
        return len(value) >= schema.get("minItems", 0) and all(
            _matches(item, schema["items"]) for item in value
        )
    return True


def validate_action(action: dict, op: str, *, tool_version: str = "baseline") -> None:
    """Check public syntax only. The environment resolves references and grades evidence."""
    if tool_version not in TOOL_VERSIONS:
        raise ValueError("Unknown tool version")
    if type(action) is not dict or set(action) != {"name", "arguments"}:
        raise ValueError("Expected an action with name and arguments")
    name, args = action["name"], action["arguments"]
    if type(name) is not str or name not in _PARAMETERS:
        raise ValueError("Unknown tool")
    if not _matches(args, _PARAMETERS[name]):
        if (
            tool_version == "clarified"
            and name == "compute"
            and type(args) is dict
            and args.get("op") == "top_k"
            and "k" in args
        ):
            raise ValueError(TOP_K_HINT)
        raise ValueError("Arguments do not match the tool schema")
    if name == "submit_answer" and type(args["value"]) is not (list if op == "top_k" else int):
        raise ValueError("Invalid answer type for the requested operation")
