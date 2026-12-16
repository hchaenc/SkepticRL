"""Frozen Dev-200 and three-level risk cohorts for the compact HF comparison.

Pass the full verified Dev records from load_split. The IDs and their original
order stay private. Report only aggregate counts and hashes of ordered ID lists.
"""

from collections import Counter

from ..benchmark.store import PINS, digest, encode
from ..scenario import RISK_GRID, Settings, sample_fault
from .batch import remaining_cases

RISK_LEVELS = (0.01, 0.10, 0.80)
DEV_SELECTION_SHA256 = "2c9fae54972c07de64b65a084f9b3c943b5ce3d06b3a9c4470489b79de156afd"
RISK_SELECTION_SHA256 = "abc3fe6133b13ff3176cf3ff7863f4c72c11d7d8873e147fef95ded0564a9578"
# SHA-256 of the original risk_pairs._matrix JSON lines restricted to RISK_LEVELS.
RISK_PROMPTS_SHA256 = "543a448ebfe58f7cd747dab1fbcc31717a3b4914c4896fdca221644791a7a79b"

_DEPLOYMENT_PER_RISK = 12
_OBSERVABLE = {"clean": 6, "duplicates": 7, "conflict": 7}
_TRIPLETS = {"truncation": 10, "stale": 10}


def _check_selection(rows, expected):
    if digest(encode([c["task_id"] for c in rows])) != expected:
        raise ValueError("Compact Dev selection or task order changed")


def dev_cases(records: list[dict]) -> list[dict]:
    """Take fixed quotas in the remaining Dev order before resolving any sampled fault."""
    remaining = remaining_cases(records)
    quotas = {**dict.fromkeys(RISK_GRID, _DEPLOYMENT_PER_RISK), **_OBSERVABLE}
    counts = Counter()
    groups, tasks = set(), set()
    for case in remaining:
        options = case["options"]
        if case["track"] == "paired":
            # As in the Pilot, a single recoverable sibling selects the whole triplet.
            family = options["fault"]
            if counts[family] < _TRIPLETS.get(family, 0):
                groups.add(case["group_id"])
                counts[family] += 1
            continue
        key = options["failure_rate"] if case["track"] == "deployment" else options["fault"]
        if counts[key] < quotas[key]:
            tasks.add(case["task_id"])
            counts[key] += 1

    rows = [c for c in remaining if c["task_id"] in tasks or c["group_id"] in groups]
    if counts != {**quotas, **_TRIPLETS} or len(rows) != 200:
        raise ValueError("Incomplete Dev-200 strata")
    _check_selection(rows, DEV_SELECTION_SHA256)
    return rows


def _deployment_fault(case):
    # The seeded sampler is the exact branch in scenario.build, independent of the model.
    settings = Settings(**case["options"])
    if settings.fault != "sample":
        raise ValueError("Expected sampled Dev deployment tasks")
    return sample_fault(settings)


def risk_cases(records: list[dict]) -> list[dict]:
    """All 349 clean remaining deployment tasks, not just the clean part of Dev-200.

    On the pinned Dev split all clean tasks passed the original prefix checks.
    At collection, verify the rendered messages against RISK_PROMPTS_SHA256 as well.
    """
    rows = [
        c
        for c in remaining_cases(records)
        if c["track"] == "deployment" and _deployment_fault(c) == "clean"
    ]
    _check_selection(rows, RISK_SELECTION_SHA256)
    return rows


def plan_summary(records: list[dict]) -> dict:
    """Describe both selections offline, without loading a tokenizer or model."""
    dev, risk = dev_cases(records), risk_cases(records)
    faults = Counter(_deployment_fault(c) for c in dev if c["track"] == "deployment")
    report = {
        "schema": "compact-dev-v1",
        "dev_sha256": PINS["dev"],
        "dev": {
            "tasks": len(dev),
            "selection_sha256": DEV_SELECTION_SHA256,
            "tasks_by_track": dict(Counter(c["track"] for c in dev)),
            "deployment_per_risk": _DEPLOYMENT_PER_RISK,
            "deployment_faults": dict(faults),
            "triplets_by_family": dict(_TRIPLETS),
            "observable_by_type": dict(_OBSERVABLE),
            "utility_track": "deployment",
        },
        "risk": {
            "tasks": len(risk),
            "selection_sha256": RISK_SELECTION_SHA256,
            "levels": list(RISK_LEVELS),
            "prompts_per_model": len(risk) * len(RISK_LEVELS),
            "prompts_sha256": RISK_PROMPTS_SHA256,
            "overlap_with_dev200": faults["clean"],
        },
    }
    return {**report, "plan_sha256": digest(encode(report))}
