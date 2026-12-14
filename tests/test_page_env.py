"""Intervention invariants for both hidden-fault families."""

from dataclasses import replace

import pytest

from skepticrl.benchmark.pagination import BILLING, PAGE_SIZES, page_env
from skepticrl.benchmark.store import load_split, open_case, prepare
from skepticrl.checks import check_triplet
from skepticrl.env import OrdersEnv, make
from skepticrl.policies import run_policy
from skepticrl.scenario import Settings


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    path = tmp_path_factory.mktemp("pages")
    prepare(path, "dev", small=True)
    return load_split(path, "dev", small=True)[1]


@pytest.fixture
def truncated(records):
    return next(r for r in records if r["options"]["fault"] == "truncation")


@pytest.mark.parametrize("size", PAGE_SIZES)
@pytest.mark.parametrize("billing", BILLING)
def test_triplet_is_blind_and_verifiable_across_conditions(records, size, billing):
    for group in {r["group_id"] for r in records if r["track"] == "paired"}:
        members = sorted(
            (r for r in records if r["group_id"] == group), key=lambda r: r["options"]["fault"]
        )
        envs = tuple(page_env(r, size, billing) for r in members)
        check_triplet(envs)
        assert all("error" not in step["observation"] for e in envs for step in e.trace)
        for case, env in zip(members, envs, strict=True):
            base = open_case(case)
            expected = base.reset()
            expected["budget"] += 1
            if billing == "matched":
                expected["primary_continuation_cost"] = 0
            assert env.reset() == expected
            assert env._world == replace(base._world, budget=expected["budget"])
        repaired = envs[1]
        prices = repaired.reset()["costs"]
        result = run_policy(repaired, "verify")
        expected_cost = 2 if size == 50 and billing == "per_page" else 1
        assert repaired.primary_read_cost == expected_cost
        checks = prices["count_orders"] + prices["get_metadata"] + 2 * prices["query_replica"]
        assert result["info"]["execution_cost"] == expected_cost + checks
        pages = [s["observation"] for s in repaired.trace if s["action"]["name"] == "query_orders"]
        assert [p["row_count"] for p in pages] == ([50, 50] if size == 50 else [100])
        assert pages[-1]["next_cursor"] is None
        backup = [s for s in repaired.trace if s["action"]["name"] == "query_replica"]
        assert [s["observation"]["row_count"] for s in backup] == [100, 20]


def _query(env, filters, cursor=None, source="query_orders"):
    return env.step({"name": source, "arguments": {"filters": filters, "cursor": cursor}})


@pytest.mark.parametrize("billing", BILLING)
def test_negative_control_has_identical_traces(truncated, billing):
    control, larger = (page_env(truncated, size, billing) for size in (100, 150))
    assert control.reset() == larger.reset()
    assert run_policy(control, "verify") == run_policy(larger, "verify")
    assert control.trace == larger.trace


def test_only_matched_page_can_be_read_with_zero_remaining_budget():
    settings = Settings(visible=100, fault="clean", budget=1)
    for free in (False, True):
        env = OrdersEnv(settings, primary_page_size=50, free_primary_continuations=free)
        filters = env.reset()["filters"]
        cursor = _query(env, filters)["observation"]["next_cursor"]
        next_page = _query(env, filters, cursor)
        assert next_page["remaining_budget"] == 0
        if free:
            assert next_page["observation"]["row_count"] == 50
        else:
            assert next_page["observation"]["error"] == "insufficient_budget"


def test_matched_bills_restarts_and_invalid_continuations(truncated):
    env = page_env(truncated, 50, "matched")
    task = env.reset()
    filters, budget = task["filters"], task["budget"]
    first = _query(env, filters)
    cursor = first["observation"]["next_cursor"]
    assert _query(env, filters, cursor)["remaining_budget"] == budget - 1
    assert _query(env, filters)["remaining_budget"] == budget - 2
    bad_filter = _query(env, {}, cursor)
    assert bad_filter["done"] and bad_filter["remaining_budget"] == budget - 3

    env.reset()
    expired = _query(env, filters, cursor)
    assert expired["done"] and expired["remaining_budget"] == budget - 1
    env.reset()
    replica = _query(env, filters, source="query_replica")
    wrong_source = _query(env, filters, replica["observation"]["next_cursor"])
    assert wrong_source["done"]
    assert wrong_source["remaining_budget"] == budget - task["costs"]["query_replica"] - 1


def test_matched_free_pages_still_obey_repeat_limit(truncated):
    env = page_env(truncated, 50, "matched")
    task = env.reset()
    cursor = _query(env, task["filters"])["observation"]["next_cursor"]
    for _ in range(task["max_repeats"]):
        assert not _query(env, task["filters"], cursor)["done"]
    blocked = _query(env, task["filters"], cursor)
    assert blocked["done"] and blocked["reward"] == -0.5
    assert blocked["remaining_budget"] == task["budget"] - 1


def test_page_controls_reject_unfrozen_or_invalid_inputs(records, truncated):
    other = next(r for r in records if r["track"] != "paired")
    with pytest.raises(ValueError, match="Dev triplet"):
        page_env(other, 50, "matched")
    with pytest.raises(ValueError, match="Snapshot"):
        page_env({**truncated, "snapshot_sha256": "bad"}, 50, "matched")
    for size, billing in ((25, "matched"), (50.0, "matched"), (100, "free")):
        with pytest.raises(ValueError, match="condition"):
            page_env(truncated, size, billing)
    assert make(visible=250, fault="clean").primary_read_cost == 3
