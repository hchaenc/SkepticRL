"""Exercise policies through the same public tool API used by an agent."""

import pytest

from skepticrl import make
from skepticrl.policies import run_policy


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


def test_adaptive_reacts_to_visible_conflict_even_when_prior_is_low():
    env = Recorder(fault="conflict", failure_rate=0.01)
    assert run_policy(env, "adaptive")["info"]["success"]
    assert "query_replica" in env.calls


def test_early_termination_prevents_further_tool_calls():
    env = Recorder(fault="clean", budget=1, visible=100)
    result = run_policy(env)
    assert result["done"] and result["reward"] == -0.5
    assert len(env.calls) <= 3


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
