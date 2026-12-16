"""No generated artifacts or ML dependencies are needed to check the compact cohorts."""

from collections import Counter

import pytest

from skepticrl.agents import compact_plan as cp
from skepticrl.agents.batch import pilot_cases, remaining_cases
from skepticrl.benchmark.generator import cases
from skepticrl.benchmark.store import digest, encode


@pytest.fixture
def dev():
    return [vars(case) for case in cases("dev")]


def _ids(rows):
    return [r["task_id"] for r in rows]


def test_dev200_fixed_quotas_and_order_without_resolving_faults(dev, monkeypatch):
    monkeypatch.setattr(cp, "sample_fault", lambda _: pytest.fail("selected by hidden fault"))
    rows = cp.dev_cases(dev)
    ids = set(_ids(rows))
    assert len(rows) == len(ids) == 200
    assert ids.isdisjoint(_ids(pilot_cases(dev)))
    assert rows == [r for r in dev if r["task_id"] in ids]
    deployment = [r["options"] for r in rows if r["track"] == "deployment"]
    assert Counter(o["failure_rate"] for o in deployment) == dict.fromkeys(cp.RISK_GRID, 12)
    paired = [r for r in rows if r["track"] == "paired"]
    groups = Counter(r["group_id"] for r in paired)
    assert len(groups) == 20 and set(groups.values()) == {3}
    assert Counter(r["options"]["fault"] for r in paired) == {
        "clean": 20,
        "stale": 10,
        "truncation": 10,
        "unrecoverable_stale": 10,
        "unrecoverable": 10,
    }
    assert Counter(r["options"]["fault"] for r in rows if r["track"] == "observable") == {
        "clean": 6,
        "conflict": 7,
        "duplicates": 7,
    }


def test_public_plan_pins_both_selections_and_counts_overlap(dev):
    risk = cp.risk_cases(dev)
    selected = cp.dev_cases(dev)
    assert risk == [
        r
        for r in remaining_cases(dev)
        if r["track"] == "deployment" and cp.sample_fault(cp.Settings(**r["options"])) == "clean"
    ]
    report = cp.plan_summary(dev)
    assert report == cp.plan_summary(dev)
    assert report.pop("plan_sha256") == digest(encode(report))
    assert report["dev"]["selection_sha256"] == digest(encode(_ids(selected)))
    assert report["dev"]["tasks_by_track"] == {"deployment": 120, "paired": 60, "observable": 20}
    assert report["dev"]["deployment_faults"] == {
        "clean": 94,
        "truncation": 11,
        "stale": 7,
        "unrecoverable": 4,
        "unrecoverable_stale": 4,
    }
    paired = report["risk"]
    assert paired["selection_sha256"] == digest(encode(_ids(risk)))
    assert paired["tasks"] == len(risk) == 349
    assert paired["levels"] == [0.01, 0.10, 0.80]
    assert paired["prompts_per_model"] == 1047
    assert paired["overlap_with_dev200"] == len(set(_ids(risk)) & set(_ids(selected))) == 94
    public = encode(report)
    assert all(task_id.encode() not in public for task_id in _ids(dev))


@pytest.mark.parametrize("select", [cp.dev_cases, cp.risk_cases])
def test_wrong_split_or_mismatched_order_is_rejected(dev, select):
    with pytest.raises(ValueError, match="full Dev"):
        select(remaining_cases(dev))
    # Swap two selected task IDs, keeping track and stratum counts unchanged.
    a, b = select(dev)[:2]
    a["task_id"], b["task_id"] = b["task_id"], a["task_id"]
    with pytest.raises(ValueError, match="selection or task order"):
        select(dev)
