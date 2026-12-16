"""Private synthetic worlds for paired HF/vLLM behavior checks outside all task splits."""

import json
from functools import cache

from ..benchmark.store import _snapshot, digest, encode
from ..env import make
from ..policies import run_policy
from ..scenario import OPS

CASES_SHA256 = "25dddf18c4e6032b685929fbaf684e7034b44afe5bcf85513837c051ee0202a2"

# Two fixed blocks of twelve ledgers. The first also gets stochastic rollouts.
# Within each block each family has primary page counts 1, 1, 2, 3.
# A conflict appends one row to >=100 visible rows, so it always needs pagination.
_CLEAN = ("clean",) * 4
_BLOCKS = (
    _CLEAN
    + ("truncation", "stale", "conflict", "stale")
    + ("unrecoverable", "unrecoverable_stale", "unrecoverable", "unrecoverable_stale"),
    _CLEAN
    + ("stale", "truncation", "truncation", "conflict")
    + ("unrecoverable_stale", "unrecoverable", "unrecoverable_stale", "unrecoverable"),
)


@cache
def _archive() -> bytes:
    rows = []
    for block, faults in enumerate(_BLOCKS):
        for index, fault in enumerate(faults):
            slot = 12 * block + index
            pair = digest(encode(["behavior-v1", slot]))[:24]
            options = {
                "seed": 8_300_000 + slot,
                "fault": fault,
                "op": OPS[slot % len(OPS)],
                "visible": (100, 100, 160, 201)[index % 4],
                "missing": 20,
                "budget": "wide",
            }
            for risk in (0.01, 0.80):
                private = {**options, "failure_rate": risk}
                env = make(**private)
                result = run_policy(env, "verify")
                if not result["info"]["success"] or any(
                    "error" in step["observation"] for step in env.trace
                ):
                    raise ValueError(f"Unsolvable behavior fixture {pair}")
                pages = sum(step["action"]["name"] == "query_orders" for step in env.trace)
                rows.append(
                    {
                        "id": digest(encode([pair, risk]))[:24],
                        "pair": pair,
                        "risk": risk,
                        "fault": fault,
                        "sampled": block == 0,
                        "pages": pages,
                        "options": private,
                        "snapshot_sha256": _snapshot(env),
                    }
                )
    return encode(rows)


def cases() -> list[dict]:
    """Return fresh driver-only records. Send only reset and tool observations to models."""
    data = _archive()
    if digest(data) != CASES_SHA256:
        raise ValueError("Behavior fixture fingerprint mismatch")
    return json.loads(data)
