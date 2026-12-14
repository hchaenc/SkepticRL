"""Chat Completions tool definitions for the orders-v0 public interface."""

from ..scenario import OPS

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


def validate_action(action: dict, op: str) -> None:
    """Check public syntax only. The environment resolves references and grades evidence."""
    if type(action) is not dict or set(action) != {"name", "arguments"}:
        raise ValueError("Expected an action with name and arguments")
    name, args = action["name"], action["arguments"]
    if type(name) is not str or name not in _PARAMETERS:
        raise ValueError("Unknown tool")
    if not _matches(args, _PARAMETERS[name]):
        raise ValueError("Arguments do not match the tool schema")
    if name == "submit_answer" and type(args["value"]) is not (list if op == "top_k" else int):
        raise ValueError("Invalid answer type for the requested operation")
