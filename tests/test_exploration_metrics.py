"""Within-task exploration, conditional opportunities and deployment-only minima."""

import json

import pytest

from skepticrl.evaluation.exploration import exploration_metrics
from skepticrl.grader import Outcome


def _group(task, risk=0.01, fault="clean", track="deployment"):
    return [
        {
            "task_id": task,
            "track": track,
            "group_id": "siblings" if track == "paired" else None,
            "policy": "standard",
            "split": "dev",
            "fault": fault,
            "risk": risk,
            "rollout": i,
            "actions": ["query_orders", "compute", "submit_answer"],
            "arguments_sha256": "private_digest",
            "cost": 1,
            "reward": 0.95,
            "success": True,
            "outcome": Outcome.ANSWER,
            "submitted": True,
            "abstained": False,
            "first_move": "compute",
            "behavior": {
                "count_check_rate": False,
                "freshness_check_rate": False,
                "replica_read_rate": False,
            },
            "skills": {"any_check": False, "extra_evidence_attempt_rate": False},
        }
        for i in range(8)
    ]


def _refusals(task, track="deployment"):
    rows = _group(task, 0.80, "unrecoverable", track)
    for r in rows:
        r.update(
            actions=["query_orders", "query_replica", "count_orders", "abstain"],
            first_move="query_replica",
            outcome=Outcome.ABSTAIN,
            submitted=False,
            abstained=True,
            cost=8,
            reward=0.3,
        )
        r["behavior"].update(count_check_rate=True, replica_read_rate=True)
        r["skills"].update(any_check=True, extra_evidence_attempt_rate=True)
    return rows


def test_opportunities_overlap_and_distinct_tasks():
    high = _group("high", 0.30)
    for r in high:
        r["skills"].update(any_check=True, extra_evidence_attempt_rate=True)
        r["actions"].insert(1, "get_metadata")
    # The other six attempts returned no receipt.
    for r in high[:2]:
        r["behavior"]["freshness_check_rate"] = True
    unavailable = _refusals("unavailable")
    for r in unavailable[:6]:
        r.update(outcome=Outcome.PREMATURE, success=False, reward=0.0, arguments_sha256="partial")
    low = _group("low", 0.05)
    low[0].update(first_move="submit_answer", outcome=Outcome.UNSUPPORTED, success=False, reward=-1)
    low[1]["skills"]["any_check"] = True  # Even an unsuccessful check rules out directness.
    mid = _group("middle", 0.075)
    mid[1].update(submitted=False, abstained=True, success=False, outcome=Outcome.REFUSAL)
    rows = high + unavailable + low + _group("lowest") + mid + _group("core", 0.20)
    result = exploration_metrics(rows)
    assert result == exploration_metrics(rows[::-1])
    assert result["minimum_met"] and result["manual_review_required"]
    events = result["tracks"]["deployment"]["events"]
    assert events["high_attempt"]["numerator"] == 16
    assert events["high_receipt"] == {
        "numerator": 10,
        "denominator": 16,
        "rate": 10 / 16,
        "contributing_tasks": 2,
        "eligible_tasks": 2,
    }
    assert events["high_count"]["numerator"] == events["high_replica"]["numerator"] == 8
    assert events["high_freshness"]["numerator"] == 2
    assert events["high_valid_refusal"] == {
        "numerator": 2,
        "denominator": 8,
        "rate": 0.25,
        "contributing_tasks": 1,
        "eligible_tasks": 1,
    }
    assert events["low_direct_submission"]["rate"] == 15 / 16
    assert events["low_correct_direct"]["rate"] == 14 / 16
    assert events["false_refusal"]["rate"] == 1 / 40
    report = json.dumps(result, allow_nan=False)
    assert all(secret not in report for secret in ("private_digest", "query_orders", "lowest"))


def test_attempts_and_sibling_successes_cannot_fill_deployment_gaps():
    sampled = _group("blocked", 0.50)
    for r in sampled:
        r["actions"].insert(1, "count_orders")
        r["skills"].update(any_check=True, extra_evidence_attempt_rate=True)
    siblings = _group("a", 0.80, track="paired") + _refusals("b", "paired")
    failed = _group("c", 0.80, "truncation", "paired")
    for r in failed:
        r.update(outcome=Outcome.WRONG, reward=-1, success=False)
    observable = _group("duplicate", 0.01, "duplicates", "observable")
    result = exploration_metrics(sampled + siblings + failed + observable)
    assert not any(result["checks"].values()) and not result["minimum_met"]
    sampled_events = result["tracks"]["deployment"]["events"]
    assert sampled_events["high_attempt"]["rate"] == 1
    assert sampled_events["high_receipt"]["rate"] == 0
    assert sampled_events["high_valid_refusal"]["rate"] is None
    assert sampled_events["low_correct_direct"]["denominator"] == 0
    paired = result["tracks"]["paired"]
    assert paired["n_tasks"] == 3 and paired["n_rollouts"] == 24
    assert paired["events"]["high_valid_refusal"]["rate"] == 1
    assert paired["diversity"]["mixed_success_failure"]["rate"] == 0
    assert paired["diversity"]["nonzero_advantages"]["rate"] == 0
    with pytest.raises(ValueError, match="triplet"):
        exploration_metrics(siblings)


def test_argument_only_alternative_vs_successful_cost_variation():
    mixed, cost = _group("mixed"), _group("cost")
    mixed[0].update(outcome=Outcome.WRONG, reward=-1, success=False, arguments_sha256="wrong")
    cost[0]["actions"].insert(0, "query_orders")
    cost[0].update(cost=2, reward=0.9, arguments_sha256="repeat")
    result = exploration_metrics(mixed + cost + _refusals("refuse"))
    assert result["minimum_met"]
    d = result["tracks"]["deployment"]["diversity"]
    assert d["mean_distinct_sequences"] == 4 / 3
    assert d["mean_distinct_argument_paths"] == 5 / 3
    assert d["multiple_sequences"]["rate"] == d["mixed_success_failure"]["rate"] == 1 / 3
    assert d["multiple_argument_paths"]["rate"] == d["reward_variation"]["rate"] == 2 / 3
    assert d["cost_only"]["rate"] == d["alternative_routes"]["rate"] == 1 / 3
    assert d["nonzero_advantages"]["rate"] == 16 / 24
    assert d["direct_and_checked"]["numerator"] == 0
    cost_only = exploration_metrics(cost + _refusals("refuse"))
    assert not cost_only["minimum_met"]
    assert not cost_only["checks"]["alternative_routes"]


def test_population_dispersion_and_centered_advantages_include_constant_groups():
    failed = _group("failed", 0.50, "unrecoverable")
    for r in failed:
        r.update(outcome=Outcome.LIMIT, success=False, reward=-0.5)
    failed[0].update(outcome=Outcome.WRONG, reward=-1)
    failed[1].update(outcome=Outcome.PREMATURE, reward=0)
    result = exploration_metrics(failed + _refusals("constant"))
    d = result["tracks"]["deployment"]["diversity"]
    assert d["mean_reward_std"] == 0.125
    assert d["mean_reward_range"] == 0.5
    assert d["failure_only_variation"]["rate"] == 0.5
    assert d["nonzero_advantages"]["rate"] == 2 / 16
    assert not result["checks"]["mixed_success_failure"]
    assert result["tracks"]["deployment"]["events"]["false_refusal"]["rate"] is None


def test_format_retries_and_truncated_prefixes_do_not_pass_route_check():
    low = _group("low")
    low[0]["actions"].insert(0, "format_error")
    low[1].update(actions=["format_error"], outcome=Outcome.FORMAT, success=False, reward=-1)
    d = exploration_metrics(low)["tracks"]["deployment"]["diversity"]
    assert d["mean_distinct_sequences"] == d["mean_distinct_argument_paths"] == 1
    low[2].update(
        actions=["query_orders", "format_error"],
        arguments_sha256="prefix",
        outcome=Outcome.LIMIT,
        success=False,
        reward=-0.5,
    )
    result = exploration_metrics(low + _refusals("refuse"))
    assert result["checks"]["mixed_success_failure"]
    assert not result["checks"]["alternative_routes"]
    assert not result["minimum_met"]


@pytest.mark.parametrize(
    "change",
    [
        {"rollout": True},
        {"rollout": 0},
        {"rollout": 8},
        {"risk": 0.5},
        {"fault": "stale"},
        {"task_id": "other"},
        {"track": "observable"},
        {"group_id": "unrelated"},
        {"split": "test"},
        {"policy": "verify"},
        {"arguments_sha256": None},
        {"reward": float("nan")},
    ],
)
def test_reject_inconsistent_or_incomplete_rollouts(change):
    rows = _group("test")
    rows[1].update(change)
    with pytest.raises(ValueError):
        exploration_metrics(rows)


def _checked(row):
    row["actions"].insert(1, "count_orders")
    row["skills"].update(any_check=True, extra_evidence_attempt_rate=True)
    row["behavior"]["count_check_rate"] = True
    row.update(cost=2, reward=0.9, first_move="count_orders")


def _wrong(row):
    row.update(outcome=Outcome.WRONG, success=False, reward=-1)


def test_source_counts_partition_nonzero_advantages_and_preserve_risk_and_fault():
    mixed = _group("m", 0.3, "truncation")
    _checked(mixed[0])
    for r in mixed[1:]:
        _wrong(r)
    cost = _group("c", 0.80)
    _checked(cost[0])
    failed = _group("f", 0.20, "stale")
    for r in failed:
        r.update(outcome=Outcome.LIMIT, success=False, reward=-0.5, submitted=False)
    _wrong(failed[0])
    failed[1].update(outcome=Outcome.PREMATURE, reward=0)
    rows = mixed + cost + failed + _group("z", 0.05)
    signals = exploration_metrics(rows)["tracks"]["deployment"]["signals"]
    total = signals["all"]["all"]
    assert total["nonzero_advantages"]["rate"] == 18 / 32
    for key, n in {
        "mixed_success_failure": 8,
        "cost_only": 8,
        "failure_only_variation": 2,
        "constant": 0,
    }.items():
        source = total["by_source"][key]
        assert source["tasks"]["rate"] == 1 / 4
        assert source["nonzero_advantages"]["rate"] == n / 8
        assert source["share_of_nonzero"]["rate"] == n / 18
    assert signals["mid"]["all"]["nonzero_advantages"]["rate"] == 2 / 8
    assert signals["low"]["clean"]["by_source"]["constant"]["share_of_nonzero"]["rate"] is None
    assert signals["low"]["fault"]["nonzero_advantages"]["rate"] is None
    high = signals["high"]
    assert high["fault"]["verification_rescue_rate"]["rate"] == 1
    assert high["clean"]["verification_rescue_rate"]["rate"] is None
    assert high["all"]["direct_and_checked"]["rate"] == 1
    assert high["all"]["checked_reward_advantage"]["rate"] == 0.5
    assert high["all"]["mean_checked_minus_direct"] == pytest.approx((1.9 - 0.05) / 2)
    assert total["verification_rescue_rate"]["rate"] == 1 / 2


def test_rescue_requires_real_evidence_and_failed_direct_submission_on_a_fault():
    a = _group("a", 0.5, "stale")
    _checked(a[0])
    a[0]["behavior"]["count_check_rate"] = False
    _wrong(a[1])
    b = _group("b", 0.5, "stale")
    _checked(b[0])
    b[1].update(outcome=Outcome.FORMAT, success=False, submitted=False, reward=-1)
    c = _group("c", 0.5)
    _checked(c[0])
    _wrong(c[1])
    d = _group("d", 0.5, "truncation")
    _checked(d[0])
    for r in d[1:6]:
        _checked(r)
        _wrong(r)
    _wrong(d[6])
    high = exploration_metrics(a + b + c + d)["tracks"]["deployment"]["signals"]["high"]
    # An isolated rescue can coexist with worse checked rewards on average.
    assert high["fault"]["verification_rescue_rate"]["rate"] == 1 / 3
    assert high["all"]["verification_rescue_rate"]["denominator"] == 3
    assert high["fault"]["direct_and_checked"]["rate"] == 2 / 3
    assert high["fault"]["checked_reward_advantage"]["rate"] == 0
    assert high["fault"]["checked_reward_advantage"]["denominator"] == 2
    assert high["clean"]["checked_reward_advantage"]["rate"] == 1


def test_distinct_task_thresholds_exact_population_and_cost_share_boundary():
    rows = []
    for i in range(25):
        group = _refusals(f"unavailable{i}")
        if i >= 3:
            for r in group:
                r.update(outcome=Outcome.PREMATURE, success=False, reward=0.0)
        rows.extend(group)
    for i in range(50):
        group = _group(f"stale{i}", 0.3, "stale")
        if i < 8:
            _checked(group[0])
        for r in group[1 if i < 8 else 0 :]:
            _wrong(r)
        rows.extend(group)
    for i in range(60):
        group = _group(f"clean{i}", 0.5)
        if i < 6:
            _checked(group[0])
        rows.extend(group)
    for i in range(135):
        group = _group(f"mid{i}", 0.1)
        _checked(group[0])
        if i < 37:
            _wrong(group[1])
        rows.extend(group)
    low = []
    for i in range(180):
        group = _group(f"low{i}", 0.01)
        if i == 0:
            _checked(group[0])
        if i >= 18:
            for r in group:
                _checked(r)
        low.extend(group)
    rows.extend(low)
    exact = exploration_metrics(rows)
    assert exact["minimum_met"] and exact["feasibility_met"]
    for key, rule in exact["feasibility"].items():
        if key == "cost_only_share":
            assert rule["numerator"] == 105 and rule["denominator"] == 150
            assert rule["rate"] == 0.70
        else:
            assert rule["numerator"] == rule["minimum_tasks"]
            assert rule["denominator"] == rule["expected_denominator"]
        assert rule["met"]
    missing = exploration_metrics(rows[:-8])
    assert not missing["feasibility_met"]
    assert not missing["feasibility"]["low_correct_direct"]["met"]
    assert not missing["feasibility"]["mixed_success_failure"]["met"]
    _checked(low[8])
    excess = exploration_metrics(rows)
    assert excess["minimum_met"] and not excess["feasibility_met"]
    assert not excess["feasibility"]["cost_only_share"]["met"]
    empty = exploration_metrics(_group("only"))
    assert empty["feasibility"]["cost_only_share"]["rate"] is None
    assert not empty["feasibility"]["cost_only_share"]["met"]


def test_markdown_has_no_artificial_base_observations_or_pilot_verdicts():
    from skepticrl.evaluation.exploration_report import exploration_markdown

    def arm(rows):
        metrics = exploration_metrics(rows)
        diagnostics = [
            "episode_format_error_rate",
            "terminal_format_error_rate",
            "conditional_decision_success",
        ]
        return {
            **metrics,
            "status": "diagnostic_only",
            "format": {**dict.fromkeys(diagnostics), "counts": {k: {} for k in diagnostics}},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "truncations": 0},
        }

    cases = _group("private")
    result = {
        "design": {"rollouts_per_task": 8, "fixture": True, "profile": "smoke"},
        "arms": {"base": arm(cases), "full": arm(cases + _group("hidden", track="observable"))},
    }
    report = exploration_markdown(result)
    assert "base · 1 tasks · 8 rollouts" in report
    assert "full · 2 tasks · 16 rollouts" in report
    assert "| Event | base | full |" in report
    assert "| Event | full |" in report
    assert "### Paired" not in report
    assert " · met" not in report
    assert "Sources of nonzero advantages" in report
    assert "private" not in report
