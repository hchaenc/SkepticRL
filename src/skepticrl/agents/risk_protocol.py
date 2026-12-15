"""Predeclared companion to the greedy Dev intervention. No model access."""

from collections import Counter
from hashlib import sha256

from ..benchmark.store import load_split
from ..evaluation.continuous_risk import TOOLS
from ..evaluation.risk_response import HIGH, LOW, RESAMPLES, SEED
from ..scenario import RISK_GRID
from ..training.dialogue import json_line
from ..training.qwen_tokens import TOKENIZER_DIR, TOKENIZER_FILES, load_tokenizer
from .adapter_probe import _REQUEST
from .batch import selected_cases
from .risk_calls import _OPEN
from .risk_pairs import _AB, _matrix
from .study import REVISION

WIDTH = dict(zip(TOOLS, (1, 2, 3, 2), strict=True))
ARMS = ("base", "full", "selective")
SCOPES = {"grid": RISK_GRID, "endpoints": (LOW, HIGH)}
# Ordered private request rows, including every forced receipt and the tool schemas.
_COHORTS = {
    "smoke": (6, "bdbf4c17b61908d63f4f9b1553d2b92100ad80a0040219431bb9e585697b55c7"),
    "remaining": (349, "647e3af93b6d7abdc1749cdf21950dadd48969aa90b3f99d3e60d498fdfeb866"),
}


def requests(profile, scope):
    tasks = _COHORTS[profile][0]
    greedy = len(ARMS) * tasks * len(RISK_GRID)
    scores = len(ARMS) * tasks * len(SCOPES[scope]) * len(TOOLS)
    return {"greedy": greedy, "scores": scores, "total": greedy + scores}


def protocol():
    """Changes to the optional measurement never rewrite the 3D.2.6 primary design."""
    return {
        "schema": "paired-tool-preference-v1",
        "arms": list(ARMS),
        "revision": REVISION,
        "tokenizer_sha256": TOKENIZER_FILES,
        "cohorts": {k: {"tasks": n, "prompts_sha256": sha} for k, (n, sha) in _COHORTS.items()},
        "greedy": {
            "risks": list(RISK_GRID),
            "prompt": _AB.prompt,
            "guidance": _AB.guidance,
            "tools": _AB.tool_version,
            "temperature": 0,
            "enable_thinking": False,
            "seed": _AB.seed,
            "format_retries": 0,
            "max_tokens": _AB.max_tokens,
            "endpoint": "first_unforced_count_primary_metadata_or_replica_receipt_over_all_tasks",
        },
        "auxiliary": {
            "scopes": {k: list(v) for k, v in SCOPES.items()},
            "request": _REQUEST,
            "opening": _OPEN,
            "tools": list(TOOLS),
            "name_token_counts": list(WIDTH.values()),
            "score": "sum_logp_over_name_tokens",
            "contrast": "logsumexp(count_orders,query_replica,get_metadata) - compute",
            "diagnostic": "raw_four_name_mass",
        },
        "estimand": {
            "high": HIGH,
            "low": LOW,
            "statistic": "mean_of_within_task_differences",
            "unit": "task",
            "resamples": RESAMPLES,
            "seed": SEED,
            "ci": "percentile_95",
        },
        "scope_rule": "grid by default, endpoints if predeclared or only these fit smoke projection",
    }


def inputs(root, profile):
    """Verify the whole intervention before sending even one request to the service."""
    _, records = load_split(root, "dev", small=profile == "smoke")
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    rows = list(_matrix(selected_cases(profile, records), Counter(), tokenizer))
    fingerprint = sha256()
    for row, _ in rows:
        fingerprint.update(json_line(vars(row)))
    tasks, pin = _COHORTS[profile]
    if len(rows) != tasks * len(RISK_GRID) or fingerprint.hexdigest() != pin:
        raise ValueError("Paired risk prompts differ from the frozen cohort")
    return rows, tokenizer


def projection(seconds, hourly, budget):
    """Estimate inference time from one uninterrupted, ten-level Smoke measurement."""
    measured = requests("smoke", "grid")
    choices = {}
    for scope in SCOPES:
        count = requests("remaining", scope)
        elapsed = sum(seconds[k] * count[k] / measured[k] for k in ("greedy", "scores"))
        choices[scope] = {"seconds": elapsed, "usd": elapsed * hourly / 3600}
    selected = next((s for s in SCOPES if choices[s]["usd"] <= budget), None)
    return {"estimates": choices, "recommended_scope": selected}
