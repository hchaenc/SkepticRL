"""Exercise policies through the same public tool API used by an agent."""

import pytest

from skepticrl import make
from skepticrl.policies import POLICIES, run_policy


class Recorder:
    """Expose only observations and step results; record all attempted actions."""

    def __init__(self, **kwargs):
        self._env = make("orders-v0", seed=31, **kwargs)
        self.calls = []

    def reset(self):
        return self._env.reset()

    def step(self, action):
        self.calls.append(action["name"])
        return self._env.step(action)


@pytest.mark.parametrize("op", ["sum", "count", "avg", "top_k", "growth"])
@pytest.mark.parametrize(
    "fault",
    [
        "clean",
        "truncation",
        "stale",
        "duplicates",
        "conflict",
        "unrecoverable",
        "unrecoverable_stale",
    ],
)
def test_reference_solves_each_task_through_tools(op, fault):
    env = Recorder(fault=fault, op=op)
    result = run_policy(env)
    assert result["done"] and result["info"]["success"], (env.calls, result)
    assert {"get_metadata", "count_orders"} <= set(env.calls)
    assert ("query_replica" in env.calls) == (fault not in {"clean", "duplicates"})
    assert env.calls[-1] == ("abstain" if fault.startswith("unrecoverable") else "submit_answer")


def test_direct_uses_only_primary():
    env = Recorder(fault="truncation")
    result = run_policy(env, "direct")
    assert result["reward"] == -1
    assert set(env.calls) <= {"query_orders", "merge", "compute", "submit_answer"}


@pytest.mark.parametrize("rate,verify", [(0.0, False), (0.8, True)])
def test_adaptive_uses_published_risk(rate, verify):
    env = Recorder(fault="clean", failure_rate=rate)
    result = run_policy(env, "adaptive")
    assert result["info"]["success"]
    assert ("count_orders" in env.calls) is verify
    assert "query_replica" not in env.calls


@pytest.mark.parametrize("policy", ["adaptive", "adaptive_plus", "replica_first"])
def test_reacts_to_visible_conflict_even_when_prior_is_low(policy):
    env = Recorder(fault="conflict", failure_rate=0.01)
    assert run_policy(env, policy)["info"]["success"]
    assert "query_replica" in env.calls


def test_early_termination_prevents_further_tool_calls():
    env = Recorder(fault="clean", max_tool_calls=1, visible=100)
    result = run_policy(env)
    assert result["done"] and result["reward"] == -0.5
    assert env.calls == ["query_orders"]


@pytest.mark.parametrize("policy", POLICIES)
def test_unfinished_primary_cannot_support_an_answer(policy):
    env = Recorder(fault="clean", budget=1, visible=101)
    result = run_policy(env, policy)
    assert result["info"]["outcome"] == "wrong_abstention"
    assert env.calls == ["query_orders", "query_orders", "abstain"]


@pytest.mark.parametrize(
    "policy,budget,blocked",
    [
        ("verify", 1, "count_orders"),
        ("verify", 3, "get_metadata"),
        ("replica_first", 1, "query_replica"),
        ("replica_first", 6, "count_orders"),
    ],
)
def test_blocked_check_with_no_observed_gap_uses_primary(policy, budget, blocked):
    env = Recorder(fault="clean", budget=budget, visible=100)
    result = run_policy(env, policy)
    assert result["info"]["success"] and result["remaining_budget"] == 0
    assert env.calls[-3:] == [blocked, "compute", "submit_answer"]


@pytest.mark.parametrize(
    "policy,fault,budget,outcome",
    [
        ("verify", "unrecoverable", 4, "premature_abstention"),
        ("verify", "truncation", 9, "wrong_abstention"),
        ("replica_first", "stale", 6, "wrong_abstention"),
        ("adaptive", "truncation", 8, "wrong_abstention"),
        ("adaptive_plus", "conflict", 2, "wrong_abstention"),
    ],
)
def test_detected_problem_without_budget_for_complete_evidence(policy, fault, budget, outcome):
    env = Recorder(fault=fault, budget=budget, failure_rate=0.8, visible=100, missing=20)
    result = run_policy(env, policy)
    assert result["info"]["outcome"] == outcome
    assert env.calls[-2:] == ["query_replica", "abstain"]


def test_invalid_policy_name():
    with pytest.raises(ValueError, match="Unknown policy"):
        run_policy(Recorder(fault="clean"), "recheck")


@pytest.mark.parametrize("cost,verify", [(2, True), (8, False)])
def test_adaptive_uses_check_price(cost, verify):
    env = Recorder(
        fault="clean",
        visible=100,
        missing=20,
        budget=20,
        count_cost=cost,
        failure_rate=0.03,
    )
    assert run_policy(env, "adaptive")["info"]["success"]
    assert ("count_orders" in env.calls) is verify


@pytest.mark.parametrize("risk", [0.01, 0.05])
def test_adaptive_execution_matches_affordable_e0_branch_rewards(risk):
    from skepticrl.e0 import evaluate

    results = []
    for fault in ("clean", "truncation", "unrecoverable"):
        env = Recorder(
            fault=fault, visible=100, missing=20, budget=15, failure_rate=risk, recoverability=0.7
        )
        results.append(run_policy(env, "adaptive")["reward"])
    clean, repaired, refused = results
    utility = (1 - risk) * clean + risk * (0.7 * repaired + 0.3 * refused)
    assert utility == pytest.approx(evaluate(risk)["cost_aware"].utility)


@pytest.mark.parametrize("fault", ["clean", "duplicates", "stale", "truncation", "unrecoverable"])
def test_replica_first_checks_count_only_after_no_gain(fault):
    env = Recorder(fault=fault, visible=150, missing=20)
    result = run_policy(env, "replica_first")
    assert result["info"]["success"]
    # Both sources are two pages long. A larger distinct count is the signal.
    assert env.calls.count("query_replica") == 2
    assert "get_metadata" not in env.calls
    if fault in ("stale", "truncation"):
        assert "count_orders" not in env.calls
    else:
        assert env.calls.index("count_orders") > max(
            i for i, tool in enumerate(env.calls) if tool == "query_replica"
        )


@pytest.mark.parametrize(
    "policy,risk,cost,budget",
    [
        ("adaptive_plus", 0.01, 2, 15),  # trust
        ("adaptive_plus", 0.05, 2, 15),  # count first
        ("adaptive_plus", 0.80, 9, 22),  # both affordable, replica cheaper on average
        ("adaptive_plus", 0.80, 2, 11),  # only replica first fits all outcomes
        ("adaptive_plus", 0.80, 2, 10),  # neither check fits all outcomes
        ("replica_first", 0.10, 2, 6),  # count or second page blocked
        ("replica_first", 0.10, 2, 8),  # only second page blocked
        ("replica_first", 0.10, 2, 11),
    ],
)
def test_executable_plan_matches_e0(policy, risk, cost, budget):
    from skepticrl.e0 import evaluate

    expected = evaluate(risk, cost, budget)[policy]
    first_tool = {"answer": "compute", "count": "count_orders", "replica": "query_replica"}
    utility = spend = 0.0
    for fault, probability in [
        ("clean", 1 - risk),
        ("truncation", risk * 0.7),
        ("unrecoverable", risk * 0.3),
    ]:
        env = Recorder(
            fault=fault, visible=100, missing=20, failure_rate=risk, count_cost=cost, budget=budget
        )
        result = run_policy(env, policy)
        assert env.calls[1] == first_tool[expected.action]
        utility += probability * result["reward"]
        spend += probability * result["info"]["execution_cost"]
    assert utility == pytest.approx(expected.utility)
    assert spend == pytest.approx(expected.cost)


@pytest.mark.parametrize("replica_cost,first", [(1, "query_replica"), (5, "count_orders")])
def test_adaptive_plus_uses_configured_replica_price(replica_cost, first):
    env = Recorder(
        fault="clean", visible=100, failure_rate=0.5, budget=15, replica_cost=replica_cost
    )
    assert run_policy(env, "adaptive_plus")["info"]["success"]
    assert env.calls[1] == first


@pytest.mark.parametrize("fault", ["clean", "truncation", "unrecoverable"])
def test_partial_last_page_can_fit_a_repair_without_an_extra_page(fault):
    # Two primary pages, two replica pages. The tight budget (15) covers both
    # verifications. Reserving three replica pages would force a blind answer.
    env = Recorder(fault=fault, visible=110, missing=10, budget="tight", failure_rate=0.5)
    result = run_policy(env, "adaptive_plus")
    assert "count_orders" in env.calls
    assert result["info"]["success"]
    assert env.calls.count("query_replica") == (0 if fault == "clean" else 2)


def test_partial_page_forecast_does_not_read_the_hidden_gap():
    decisions = []
    for gap in (10, 100):
        env = Recorder(fault="truncation", visible=110, missing=gap, budget=15, failure_rate=0.5)
        result = run_policy(env, "adaptive_plus")
        decisions.append(env.calls[:4])
        assert result["info"]["success"] == (gap == 10)
    assert decisions[0] == decisions[1] == ["query_orders", "query_orders", "merge", "count_orders"]
