"""The two short schedules depend on public risks only."""

import json
from collections import Counter

import pytest

from skepticrl import scenario
from skepticrl.benchmark.store import digest, encode
from skepticrl.training import grpo_schedule as schedule
from skepticrl.training.sampling import plan_cases


def test_natural_windows_and_maximum_overlap():
    natural, balanced = map(schedule.schedule, ("a", "b"))
    assert natural["indices"] == list(range(16, 64))
    assert natural["risk_counts"] == [
        {"low": 5, "mid": 10, "high": 1},
        {"low": 7, "mid": 6, "high": 3},
        {"low": 8, "mid": 5, "high": 3},
    ]
    quota = {"low": 10, "mid": 4, "high": 2}
    assert balanced["risk_counts"] == [quota] * 3
    assert natural["extra_indices"] == []
    assert balanced["extra_indices"] == [91, 92, 94, 96, 97, 100, 104, 106, 107, 108, 109]
    assert balanced["matched_slots"] == [10, 13, 14]
    for step, original in enumerate(natural["risk_counts"]):
        window = slice(16 * step, 16 * (step + 1))
        matched = 0
        seen = Counter()
        for index, risk, chosen in zip(
            natural["indices"][window],
            natural["risks"][window],
            balanced["indices"][window],
            strict=True,
        ):
            key = schedule.band(risk)
            seen[key] += 1
            assert (chosen == index) == (seen[key] <= quota[key])
            matched += chosen == index
        assert matched == sum(min(original[k], n) for k, n in quota.items())
        assert balanced["matched_slots"][step] == matched


@pytest.mark.parametrize("arm", ["a", "b"])
def test_public_only_and_replayable(monkeypatch, arm):
    def no_fault(*args):
        pytest.fail("The schedule cannot draw or inspect a fault")

    monkeypatch.setattr(scenario, "sample_fault", no_fault)
    plan = schedule.schedule(arm)
    assert json.loads(encode(plan)) == schedule.schedule(arm)
    assert plan["windows"] == [16, 16, 16]
    assert plan["next_unused_index"] == 110
    assert len(set(plan["indices"])) == 48
    assert all(16 <= i < 64 or 90 <= i < 110 for i in plan["indices"])
    cases = [plan_cases("rl", 1, offset=i)[0] for i in plan["indices"]]
    assert plan["cases_sha256"] == digest(encode(cases))
    assert all(c.options["fault"] == "sample" for c in cases)
    assert plan["risks"] == [scenario.sample_training_risk(c.options["seed"]) for c in cases]
    for step in range(3):
        window = plan["risks"][16 * step : 16 * (step + 1)]
        assert Counter(map(schedule.band, window)) == plan["risk_counts"][step]


def test_rejects_invalid_inputs_and_exhausted_reserve(monkeypatch):
    with pytest.raises(ValueError, match="arm"):
        schedule.schedule("pilot")
    with pytest.raises(ValueError, match="advertised risk"):
        schedule.band(0.06)
    monkeypatch.setattr(schedule, "_EXTRAS", range(90, 109))
    with pytest.raises(ValueError, match="pool"):
        schedule.schedule("b")


def test_rejects_a_forced_fault_in_the_candidate_pool(monkeypatch):
    def changed(*args, **kwargs):
        cases = plan_cases(*args, **kwargs)
        if kwargs["offset"] == 90:
            cases[0].options["fault"] = "clean"
        return cases

    monkeypatch.setattr(schedule, "plan_cases", changed)
    with pytest.raises(ValueError, match="calibrated"):
        schedule.schedule("b")
