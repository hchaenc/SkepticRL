"""Within-task response to a published-risk intervention at a shared decision point."""

from random import Random

from ..scenario import RISK_GRID
from .metrics import _interval

LOW, HIGH = RISK_GRID[0], RISK_GRID[-1]
RESAMPLES, SEED = 1000, 42


def paired_response(task_ids, observations):
    """One complete grid in frozen task order. Invalid actions enter as False, never missing.

    The caller must verify the prompt set and receipts independently. Pass the same
    task order to every arm to reuse the paired bootstrap draws.
    """
    tasks = list(task_ids)
    panel = {key: {} for key in tasks}
    if not tasks or len(panel) != len(tasks):
        raise ValueError("Expected distinct paired risk tasks")
    for key, risk, receipt in observations:
        if key not in panel or risk not in RISK_GRID or type(receipt) is not bool:
            raise ValueError("Unexpected paired risk observation")
        if risk in panel[key]:
            raise ValueError("Duplicate paired risk observation")
        panel[key][risk] = receipt
    if any(len(row) != len(RISK_GRID) for row in panel.values()):
        raise ValueError("Incomplete paired risk grid")

    # Keep whole tasks together. Only the two frozen endpoints enter the contrast.
    n = len(tasks)
    delta = [row[HIGH] - row[LOW] for row in panel.values()]
    rng = Random(SEED)
    samples = [sum(rng.choices(delta, k=n)) / n for _ in range(RESAMPLES)]
    return {
        "tasks": n,
        "by_risk": [
            {"failure_rate": risk, "checked": sum(row[risk] for row in panel.values())}
            for risk in RISK_GRID
        ],
        "high_only": delta.count(1),
        "low_only": delta.count(-1),
        "high_minus_low": sum(delta) / n,
        "ci95": _interval(samples),
    }
