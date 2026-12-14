"""The 800-task extension is a fixed, disjoint complement of the 100-task Dev Pilot."""

from collections import Counter

import pytest

from skepticrl.agents import audit, batch
from skepticrl.benchmark.generator import cases
from skepticrl.benchmark.store import digest, encode, load_split, prepare, split_path
from skepticrl.scenario import RISK_GRID


def test_remaining_preserves_dev_order_triplets_and_every_deployment_draw():
    records = [vars(c) for c in cases("dev")]
    pilot = batch.selected_cases("pilot", records)
    remaining = batch.selected_cases("remaining", records)
    excluded = {r["task_id"] for r in pilot}
    assert remaining == [r for r in records if r["task_id"] not in excluded]
    ids = [r["task_id"] for r in remaining]
    assert len(set(ids)) == 800
    assert digest(encode(ids)) == "859108352fecf80ab01e4bf5ca986ac6fe1ba4c4de165af90cd4aa14cce00a62"
    assert Counter(r["track"] for r in remaining) == {
        "paired": 270,
        "observable": 80,
        "deployment": 450,
    }
    groups = Counter(r["group_id"] for r in remaining if r["group_id"])
    assert len(groups) == 90 and set(groups.values()) == {3}
    assert not set(groups).intersection(r["group_id"] for r in pilot)
    risks = [r["options"]["failure_rate"] for r in remaining if r["track"] == "deployment"]
    assert Counter(risks) == {risk: 45 for risk in RISK_GRID}
    assert batch.selected_cases("full", records) == records


def test_remaining_rejects_missing_or_duplicated_tasks_and_broken_groups():
    records = [vars(c) for c in cases("dev")]
    for bad in (records[:-1], records[:-1] + [records[0]]):
        with pytest.raises(ValueError, match="900 unique"):
            batch.remaining_cases(bad)
    paired = next(c for c in batch.remaining_cases(records) if c["track"] == "paired")
    paired["group_id"] = "different"
    with pytest.raises(ValueError, match="complete triplets"):
        batch.remaining_cases(records)


def test_remaining_driver_and_replay_share_selection_and_detect_drift(tmp_path, monkeypatch):
    # Exercise the full driver on a tiny fixture. The real cohort is pinned separately above.
    prepare(tmp_path, "dev", small=True)
    fixture = load_split(tmp_path, "dev", small=True)
    split_path(tmp_path, "dev", small=False).mkdir(parents=True)

    def load(root, split, *, small):
        assert root == tmp_path and split == "dev" and not small
        return fixture

    for module in (batch, audit):
        monkeypatch.setattr(module, "load_split", load)
    monkeypatch.setattr(batch, "remaining_cases", lambda records: records[::-1])
    cfg = batch.RunConfig(profile="remaining", prompt="standard", traces=True)
    report = batch.evaluate_agents(tmp_path, cfg, resamples=0)
    assert report.parent == tmp_path / "v0.1/full/agents/dev/remaining/mock/default/standard"
    loaded = audit.load_audited_run(report.parent, tmp_path)
    assert loaded["settings"]["profile"] == "remaining"
    assert [r["task_id"] for r in loaded["rows"]] == [c["task_id"] for c in fixture[1][::-1]]
    monkeypatch.setattr(batch, "remaining_cases", lambda records: records)
    with pytest.raises(ValueError, match="Cohort differs"):
        audit.load_audited_run(report.parent, tmp_path)
