"""Behavior controls use only the synthetic driver, without opening any task split."""

import json
from collections import Counter, defaultdict

import pytest

from skepticrl.agents import behavior_cases
from skepticrl.agents.behavior_cases import CASES_SHA256, cases
from skepticrl.agents.loop import run_agent
from skepticrl.agents.prompts import initial_messages
from skepticrl.benchmark.generator import SPLITS
from skepticrl.benchmark.store import _snapshot, digest, encode
from skepticrl.env import make
from skepticrl.scenario import OPS
from skepticrl.training import mix, sampling
from skepticrl.training.dialogue import _Playback, demonstrate
from skepticrl.training.probe_reference import _FIXTURES


def test_frozen_private_driver_and_disjoint_ledgers(monkeypatch):
    rows = cases()
    assert digest(encode(rows)) == CASES_SHA256
    assert len(rows) == len({r["id"] for r in rows}) == 48
    seeds = Counter(r["options"]["seed"] for r in rows)
    assert seeds == {i: 2 for i in range(8_300_000, 8_300_024)}
    # Compare reserved ranges, including discarded training candidates. No split is read.
    assert min(seeds) >= (1 + len(SPLITS)) * 100_000
    assert min(seeds) >= max(sampling._BASES.values()) + sampling._CAPACITY
    assert min(seeds) >= max(s.base for s in mix.STREAMS.values()) + mix._CAPACITY
    assert min(seeds) >= 8_200_000 + len(_FIXTURES)
    assert len({r["snapshot_sha256"] for r in rows}) == 48
    rows[0]["options"]["seed"] = -1
    assert digest(encode(cases())) == CASES_SHA256
    monkeypatch.setattr(behavior_cases, "CASES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        cases()


def test_only_published_risk_changes_within_each_pair():
    paired = defaultdict(list)
    for row in cases():
        paired[row["pair"]].append(row)
    assert len(paired) == 24
    for low, high in paired.values():
        assert (low["risk"], high["risk"]) == (0.01, 0.80)
        assert low["options"] == {**high["options"], "failure_rate": 0.01}
        assert low["sampled"] == high["sampled"]
        left, right = (make(**r["options"]) for r in (low, high))
        assert left._world == right._world
        assert left.reset() == {**right.reset(), "failure_rate": 0.01}
        for row, env in ((low, left), (high, right)):
            assert row["snapshot_sha256"] == _snapshot(env)
            user = initial_messages(env.reset(), "standard", guidance="pagination")[1]
            payload = json.loads(user["content"])
            assert payload["failure_rate"] == row["risk"]
            assert not (payload.keys() & row.keys())
            assert not (payload.keys() & {"seed", "visible", "missing"})


@pytest.mark.parametrize("sampled", [True, False])
def test_each_half_balances_primary_page_counts(sampled):
    rows = [r for r in cases() if r["sampled"] is sampled and r["risk"] == 0.01]
    assert len(rows) == 12
    assert {r["options"]["op"] for r in rows} == set(OPS)
    for family in (
        {"clean"},
        {"truncation", "conflict", "stale"},
        {"unrecoverable", "unrecoverable_stale"},
    ):
        members = [r for r in rows if r["fault"] in family]
        assert {r["fault"] for r in members} == family
        assert sorted(r["pages"] for r in members) == [1, 1, 2, 3]


def test_standard_ab_can_complete_each_world_including_timestamp_checks():
    for row in cases():
        env = make(**row["options"])
        assert row["fault"] == row["options"]["fault"]
        trace = demonstrate(env, "freshness").trace
        backend = _Playback([s["action"] for s in trace])
        result = run_agent(
            env, backend, "standard", seed=42, guidance="pagination", tool_version="clarified"
        )
        assert not result["format_errors"]
        assert result["final"]["info"]["success"]
        names = [s["action"]["name"] for s in env.trace]
        assert names.count("query_orders") == row["pages"]
        if row["fault"].endswith("stale"):
            assert names.count("get_metadata") == 2
        if row["fault"] != "clean":
            assert "query_replica" in names
        assert (names[-1] == "abstain") == row["fault"].startswith("unrecoverable")
