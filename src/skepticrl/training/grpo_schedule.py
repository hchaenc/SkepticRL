"""Deterministic Train schedules for the short GRPO comparison."""

from collections import Counter

from ..benchmark.store import digest, encode
from ..scenario import RISK_GRID, Settings
from .sampling import plan_cases

WINDOW = 16
STEPS = 3
QUOTA = {"low": 10, "mid": 4, "high": 2}
_START = 16
# Reserve the entire candidate pool for both arms, including skipped indices.
_EXTRAS = range(90, 110)


def band(risk: float) -> str:
    if risk not in RISK_GRID:
        raise ValueError("Unknown advertised risk")
    return "low" if risk <= 0.05 else "mid" if risk < 0.30 else "high"


def _case(index):
    case = plan_cases("rl", 1, offset=index)[0]
    settings = Settings(**case.options)
    if case.track != "rl" or settings.fault != "sample" or settings.failure_rate != "train":
        raise ValueError("Expected calibrated RL Train cases")
    # Only the advertised risk is evaluated. No environment or fault draw.
    return case, settings.risk


def schedule(arm: str) -> dict:
    """Keep each window's earliest in-quota slots and fill holes in index order."""
    if arm not in ("a", "b"):
        raise ValueError("Choose short GRPO arm a or b")
    indices = list(range(_START, _START + STEPS * WINDOW))
    initial = [_case(i) for i in indices]
    cases = [case for case, _ in initial]
    risks = [risk for _, risk in initial]
    candidates = iter(_EXTRAS)
    counts, matched = [], []
    for start in range(0, len(indices), WINDOW):
        slots = range(start, start + WINDOW)
        vacancies = []
        if arm == "b":
            available = QUOTA.copy()
            for slot in slots:
                key = band(risks[slot])
                if available[key]:
                    available[key] -= 1
                else:
                    vacancies.append(slot)
            for slot in vacancies:
                for index in candidates:
                    case, risk = _case(index)
                    key = band(risk)
                    if available[key]:
                        available[key] -= 1
                        indices[slot], cases[slot], risks[slot] = index, case, risk
                        break
                else:
                    raise ValueError("Reserved Train pool cannot fill short GRPO quotas")
        observed = Counter(band(risks[slot]) for slot in slots)
        if arm == "b" and observed != QUOTA:
            raise ValueError("Invalid short GRPO window quotas")
        counts.append({k: observed[k] for k in QUOTA})
        matched.append(WINDOW - len(vacancies))

    if len({case.task_id for case in cases}) != len(indices):
        raise ValueError("Duplicate short GRPO Train case")
    return {
        "arm": arm,
        "selection": "natural" if arm == "a" else "first_in_band_then_fill",
        "indices": indices,
        "windows": [WINDOW] * STEPS,
        "cases_sha256": digest(encode(cases)),
        "risks": risks,
        "risk_counts": counts,
        "matched_slots": matched,
        "extra_indices": [i for i in indices if i in _EXTRAS],
        "next_unused_index": _EXTRAS.stop,
    }
