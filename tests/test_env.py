"""Black-box tests for observability, replay, budget enforcement and adversarial evidence."""

import json
from collections import Counter

import pytest

from skepticrl import make, make_triplet, run_policy
from skepticrl.scenario import CORE_RISKS, RISK_GRID, Settings, sample_fault, sample_training_risk


def call(env, name, **args):
    return env.step({"name": name, "arguments": args})


def read(env, tool, **args):
    result = call(env, tool, **args)
    assert not result["done"], result
    assert not result["info"] and not result["reward"]
    return result["observation"]


@pytest.mark.parametrize("fault", ["truncation", "stale"])
@pytest.mark.parametrize("visible,missing", [(100, 300), (399, 1)])
def test_hidden_world_prefixes_and_tight_budget(fault, visible, missing):
    group = make_triplet(seed=17, visible=visible, missing=missing, fault=fault, budget="tight")
    prefixes = []
    for env in group:
        assert not env.trace
        task = env.reset()
        assert not {"fault", "answer", "seed", "missing", "visible"}.intersection(task)
        page = read(env, "query_orders", filters=task["filters"])
        prefixes.append(json.dumps((task, page)))
        assert page["status"] == 200
    assert len(set(prefixes)) == 1
    assert run_policy(group[1])["remaining_budget"] == 0


def test_triplet_rejects_unreachable_reference_paths():
    with pytest.raises(ValueError):
        make_triplet(budget=2)
    with pytest.raises(ValueError):
        make_triplet(max_tool_calls=2)
    with pytest.raises(ValueError, match="complete primary"):
        make_triplet(visible=101, budget=1)


def test_replay_is_deterministic_reseed_is_fresh():
    env = make(fault="clean", seed=22)
    original = env.reset()
    run_policy(env)
    trace = env.trace
    assert env.reset() == original
    for event in trace:
        env.step(event["action"])
    assert trace == env.trace
    with pytest.raises(RuntimeError):
        env.step({})
    env.reset(seed=23)
    run_policy(env)
    assert trace != env.trace
    env.reset(seed=22)
    run_policy(env)
    assert trace == env.trace


def test_returned_views_do_not_modify_the_ledger():
    env = make(fault="clean", op="top_k", visible=100)
    task = env.reset()
    task["costs"]["query_orders"] = 0
    page = read(env, "query_orders", filters=task["filters"])
    page["rows_preview"][0]["amount_cents"] = -50
    result = read(env, "compute", handle=page["handle"], op="top_k")
    value = result["value"].copy()
    result["value"].clear()
    final = call(env, "submit_answer", value=value, evidence_handle=result["handle"])
    assert final["info"]["success"] and final["info"]["execution_cost"] == 1
    assert env.trace[0]["observation"]["rows_preview"][0]["amount_cents"] > 0


def test_guess_and_use_unrelated_evidence_are_both_rejected():
    env = make(fault="clean", op="count", visible=100)
    filters = env.reset()["filters"]
    count = read(env, "count_orders", filters=filters)
    for handle in (count["handle"], "h999"):
        result = call(env, "submit_answer", value=100, evidence_handle=handle)
        assert result["info"]["is_correct"] and not result["info"]["is_evidence_valid"]
        assert result["reward"] == -1
        env.reset()


def test_no_tolerance_or_cherry_picking_on_counts():
    env = make(fault="truncation", visible=399, missing=1, op="count")
    wrong = run_policy(env, "direct")
    assert env.trace[-1]["action"]["arguments"]["value"] == 399
    assert wrong["reward"] == -1
    assert run_policy(env, "verify")["reward"] > 0


def test_untouched_first_page_cannot_hide_later_conflict():
    env = make(fault="conflict", visible=100)
    filters = env.reset()["filters"]
    first = read(env, "query_orders", filters=filters)
    assert first["next_cursor"]
    result = read(env, "compute", handle=first["handle"], op="sum")
    assert (
        call(env, "submit_answer", value=result["value"], evidence_handle=result["handle"])[
            "reward"
        ]
        == -1
    )
    assert run_policy(env, "direct")["reward"] == -1


@pytest.mark.parametrize(
    "fault,score", [("clean", -0.3), ("truncation", -0.3), ("unrecoverable", 0)]
)
def test_early_abstention_and_priorities(fault, score):
    env = make(fault=fault, visible=100)
    filters = env.reset()["filters"]
    handles = [
        read(env, tool, filters=filters)["handle"] for tool in ("query_orders", "count_orders")
    ]
    final = call(env, "abstain", reason_code="missing_records", evidence_handles=handles)
    assert final["reward"] == score and not final["info"]["success"]


def test_evidence_chain_needs_all_replica_pages():
    env = make(fault="unrecoverable", visible=150, missing=1)
    filters = env.reset()["filters"]
    first = read(env, "query_orders", filters=filters)
    last = read(env, "query_orders", filters=filters, cursor=first["next_cursor"])
    backup = read(env, "query_replica", filters=filters)
    merged = read(env, "merge", handles=[first["handle"], last["handle"], backup["handle"]])
    count = read(env, "count_orders", filters=filters)
    final = call(
        env,
        "abstain",
        reason_code="missing_records",
        evidence_handles=[merged["handle"], count["handle"]],
    )
    assert final["reward"] == 0 and not final["info"]["success"]


@pytest.mark.parametrize("penalty", [0.2, 0.35, 0.5])
def test_lineage_through_merge_and_stale_snapshots(penalty):
    env = make(fault="unrecoverable_stale", visible=100, penalty=penalty)
    filters = env.reset()["filters"]
    pages = [
        read(env, tool, filters=filters)["handle"] for tool in ("query_orders", "query_replica")
    ]
    union = read(env, "merge", handles=pages)
    dates = [read(env, "get_metadata", source=s)["handle"] for s in ("orders", "replica")]
    result = call(
        env, "abstain", reason_code="stale_sources", evidence_handles=[union["handle"], *dates]
    )
    assert result["info"]["success"]
    assert result["reward"] == pytest.approx(0.7 - penalty * 8 / (8 + result["remaining_budget"]))


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"name": "_read", "arguments": {}},
        {"name": "merge", "arguments": {"handles": []}},
        {"name": "compute", "arguments": {"handle": "missing", "op": "sum"}},
        {"name": "query_orders", "arguments": {"filters": {}}},
        {"name": "submit_answer", "arguments": {"value": True, "evidence_handle": "h1"}},
    ],
)
def test_invalid_actions_fail_closed(invalid):
    result = make().step(invalid)
    assert result["done"] and result["reward"] == -1
    assert result["info"]["outcome"] == "format_error"


def test_cursors_scoped_to_source_and_reset():
    env = make(visible=200, fault="clean")
    filters = env.reset()["filters"]
    page = read(env, "query_orders", filters=filters)
    assert call(env, "query_replica", filters=filters, cursor=page["next_cursor"])["reward"] == -1
    env.reset()
    assert call(env, "query_orders", filters=filters, cursor=page["next_cursor"])["reward"] == -1


def test_free_tools_cannot_bypass_hard_limits():
    env = make(max_repeats=1, budget=1)
    page = read(env, "query_orders", filters=env.reset()["filters"])
    read(env, "merge", handles=[page["handle"]])
    result = call(env, "merge", handles=[page["handle"]])
    assert result["reward"] == -0.5 and result["remaining_budget"] == 0
    env.reset()
    assert (
        env.step({"name": "get_metadata", "arguments": {}}, generated_tokens=4097)["reward"] == -0.5
    )
    assert run_policy(make(max_tool_calls=1))["reward"] == -0.5


def test_denied_page_is_free_and_keeps_zero_cost_actions_available():
    env = make(fault="clean", visible=100, budget=1)
    task = env.reset()
    assert task["penalty"] == 0.5
    primary = read(env, "query_orders", filters=task["filters"])
    blocked = call(env, "query_replica", filters=task["filters"])
    assert blocked == {
        "observation": {"error": "insufficient_budget", "required_cost": 5},
        "remaining_budget": 0,
        "done": False,
        "reward": 0.0,
        "info": {},
    }
    receipt = read(env, "compute", handle=primary["handle"], op="sum")
    assert receipt["handle"] == "h2"  # the denied page created no receipt
    final = call(env, "submit_answer", value=receipt["value"], evidence_handle=receipt["handle"])
    assert final["info"]["success"] and final["reward"] == 0.5


def test_denial_hides_world_and_allows_a_cheaper_call():
    observations = []
    for fault in ("clean", "truncation", "unrecoverable"):
        env = make(fault=fault, visible=100, missing=20, budget=3)
        filters = env.reset()["filters"]
        read(env, "query_orders", filters=filters)
        denied = call(env, "query_replica", filters=filters)
        assert not denied["done"] and denied["remaining_budget"] == 2
        observations.append(denied)
        count = read(env, "count_orders", filters=filters)
        assert count["count"] == (100 if fault == "clean" else 120)
    assert observations[0] == observations[1] == observations[2]


def test_denied_second_page_does_not_justify_abstention():
    env = make(fault="truncation", visible=100, missing=20, budget=8)
    filters = env.reset()["filters"]
    primary, count, backup = [
        read(env, name, filters=filters)
        for name in ("query_orders", "count_orders", "query_replica")
    ]
    denied = read(env, "query_replica", filters=filters, cursor=backup["next_cursor"])
    assert denied["error"] == "insufficient_budget"
    result = call(
        env,
        "abstain",
        reason_code="missing_records",
        evidence_handles=[record["handle"] for record in (primary, count, backup)],
    )
    assert result["info"]["outcome"] == "wrong_abstention"
    assert result["reward"] == -0.3


@pytest.mark.parametrize("limit", [{"max_repeats": 1}, {"max_tool_calls": 2}])
def test_blocked_calls_still_count_toward_limits(limit):
    env = make(budget=1, **limit)
    filters = env.reset()["filters"]
    assert read(env, "query_replica", filters=filters)["error"] == "insufficient_budget"
    final = call(env, "query_replica", filters=filters)
    assert final["done"] and final["reward"] == -0.5 and final["remaining_budget"] == 1


def test_sampler_calibration_and_extremes():
    assert sample_fault(Settings(failure_rate=0)) == "clean"
    assert sample_fault(Settings(failure_rate=1, recoverability=0)).startswith("unrecoverable")
    for risk in (0.05, 0.5):
        draws = [sample_fault(Settings(seed=i, failure_rate=risk)) for i in range(10000)]
        faults = [f for f in draws if f != "clean"]
        assert len(faults) / len(draws) == pytest.approx(risk, abs=0.02)
        assert sum(f.startswith("unrecoverable") for f in faults) / len(faults) == pytest.approx(
            0.3, abs=0.06
        )


def test_training_risks_are_calibrated_within_each_band():
    counts, failures = Counter(), Counter()
    for seed in range(20000):
        cfg = Settings(seed=seed, failure_rate="train")
        risk = cfg.risk
        counts[risk] += 1
        failures[risk] += int(sample_fault(cfg) != "clean")
    assert set(counts) == set(RISK_GRID)
    assert sum(counts[r] for r in CORE_RISKS) / counts.total() == pytest.approx(0.8, abs=0.02)
    for risk, n in counts.items():
        assert failures[risk] / n == pytest.approx(risk, abs=5 * (risk * (1 - risk) / n) ** 0.5)


def test_training_risk_is_reproducible_public_and_shared_by_matched_worlds():
    triple = make_triplet(seed=11, failure_rate="train")
    for env in triple:
        for seed in (11, 35, 11):
            task = env.reset(seed=seed)
            assert task["failure_rate"] == sample_training_risk(seed)
            assert env.reset() == task
    assert make(seed=11).reset()["failure_rate"] == 0.1


@pytest.mark.parametrize(
    "kwargs",
    [{"penalty": 0.7}, {"budget": 0}, {"failure_rate": -1}, {"missing": 301}, {"op": "xyz"}],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)
