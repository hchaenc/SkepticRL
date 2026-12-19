"""Fixed four-way execution layout for the original ID evaluation protocol."""

import re
from collections import defaultdict
from dataclasses import dataclass

from ..benchmark.store import digest, encode
from . import final_plan
from .compact_plan import RISK_LEVELS

COUNT = 4
SCHEMA = "id-test-four-way-v1"


def identity(run_id, profile, backend):
    if not isinstance(run_id, str) or not re.fullmatch("[a-f0-9]{64}", run_id):
        raise ValueError("Four-way evaluation needs one shared 64-character lowercase hex run ID")
    return {
        "schema": SCHEMA,
        "count": COUNT,
        "run_id": run_id,
        "profile": profile,
        "backend": backend,
        "plan_sha256": final_plan.PLAN_SHA256,
    }


def directory(out, index):
    if type(index) is not int or not 0 <= index < COUNT:
        raise ValueError("Expected a shard index in 0..3")
    return out / f"shard-{index}"


@dataclass(frozen=True)
class Part:
    """Offsets into the three original arrays. Choices follow their history's episode."""

    episodes: list[int]
    histories: list[int]
    decisions: list[int]

    def metadata(self, n, index, run_id):
        slots = self.episodes + [n + i for i in self.decisions]
        return {
            "schema": SCHEMA,
            "index": index,
            "count": COUNT,
            "run_id": run_id,
            "episodes": len(self.episodes),
            "risk_histories": len(self.histories),
            "slots_per_model": len(slots),
            "slots": slots,
        }


def layout(records, eligible):
    """Round-robin by hashed unit within track, independent of outcomes and GPU order."""
    units = defaultdict(set)
    tasks = {}
    for row in records:
        track, task = row["track"], row["task_id"]
        unit = row["group_id"] if track == "paired" else task
        units[track].add(unit)
        tasks[task] = (track, unit)
    owners = {}
    for track, ids in units.items():
        ordered = sorted(ids, key=lambda uid: digest(encode([SCHEMA, track, uid])))
        for i, uid in enumerate(ordered):
            owners[track, uid] = i % COUNT
    parts = [Part([], [], []) for _ in range(COUNT)]
    for i, row in enumerate(records):
        parts[owners[tasks[row["task_id"]]]].episodes.append(i)
    levels = len(RISK_LEVELS)
    for j, row in enumerate(eligible):
        part = parts[owners[tasks[row["task_id"]]]]
        part.histories.append(j)
        part.decisions.extend(range(j * levels, (j + 1) * levels))
    return parts


def ordered(pieces, indices, size):
    """Reconstruct a complete panel by global offset before *any* statistical analysis."""
    result = [None] * size
    for rows, offsets in zip(pieces, indices, strict=True):
        for row, i in zip(rows, offsets, strict=True):
            if not 0 <= i < size or result[i] is not None:
                raise ValueError("Overlapping or invalid global slot")
            result[i] = row
    if None in result:
        raise ValueError("Incomplete global panel")
    return result
