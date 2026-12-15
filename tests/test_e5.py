import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from skepticrl.agents import e5, e5_check
from skepticrl.benchmark import store
from skepticrl.scenario import OPS, RISK_GRID


def test_e5_fixtures_cover_the_complete_tool_contract():
    report = e5_check.check_equivalence()
    assert report["fixtures"] == 7
    assert report["arms"] == ["baseline", "A", "B", "C", "D"]
    assert report["calls_per_arm"] == 60
    assert report["operations"] == sorted(OPS)
    assert report["proofs_per_arm"] == {"missing_records": 1, "stale_sources": 1}
    assert report["tools_per_arm"]["merge"] == 12
    assert len(report["tools_per_arm"]) == 8


def test_e5_detects_valid_but_semantically_different_action(monkeypatch):
    original = e5_check.public_action

    def wrong_source(action, arm):
        if action["name"] == "get_metadata":
            action = {"name": "get_metadata", "arguments": {"source": "replica"}}
        return original(action, arm)

    monkeypatch.setattr(e5_check, "public_action", wrong_source)
    with pytest.raises(ValueError, match="E5 (public chat history changed|replay mismatch)"):
        e5_check.check_equivalence()


def test_frozen_cohort_requires_no_outcomes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Test worlds must stay closed during the freeze")

    monkeypatch.setattr(store, "open_case", forbidden)
    monkeypatch.setattr(store, "load_split", forbidden)
    plan = e5.cohort()
    ids, design = e5.freeze_e5()
    assert len(ids) == len(set(ids)) == 220
    assert ids == [c.task_id for c in plan]
    assert design == json.loads(Path("docs/data/sft-protocol.json").read_bytes())["e5"]
    assert len(set(design["interface_sha256"].values())) == 5
    assert Counter(c.options["fault"] for c in plan if c.track == "paired") == {
        "clean": 30,
        "stale": 15,
        "truncation": 15,
        "unrecoverable": 15,
        "unrecoverable_stale": 15,
    }
    assert Counter(c.options["fault"] for c in plan if c.track == "observable") == {
        "clean": 10,
        "duplicates": 10,
        "conflict": 10,
    }
    assert Counter(
        c.options["failure_rate"] for c in plan if c.track == "deployment"
    ) == dict.fromkeys(RISK_GRID, 10)
    assert all(c.options["fault"] == "sample" for c in plan if c.track == "deployment")
    with pytest.raises(ValueError, match="drift"):
        next(e5.evaluate_e5(Path("unused"), None, {**design, "seed": 1}))
    with pytest.raises(ValueError, match="Incomplete"):
        e5.compare_e5([])


def test_e5_runner_keeps_control_and_reports_perturbed_minus_baseline(monkeypatch):
    task = SimpleNamespace(track="deployment", task_id="simulated", group_id=None)
    monkeypatch.setattr(e5, "cohort", lambda: [task])
    monkeypatch.setattr(store, "load_split", lambda root, split: ({}, [vars(task)]))
    calls = []

    def probe(record, prompt, cfg, client, *, split):
        calls.append(getattr(client, "arm", "baseline"))
        assert cfg.guidance == "pagination" and cfg.tool_version == "clarified"
        return {"row": dict(record, policy=prompt, split=split)}

    monkeypatch.setattr(e5, "_episode", probe)

    def stub(arms, *, resamples, seed):
        assert list(arms) == list(e5.CONDITIONS)
        assert resamples == 1000 and seed == 42
        return {"pairs": [{"left": "baseline", "right": "D"}, {"left": "A", "right": "B"}]}

    monkeypatch.setattr(e5, "compare_prompt", stub)
    _, spec = e5.freeze_e5()
    results = list(e5.evaluate_e5(Path("unused"), object(), spec))
    assert calls == list(e5.CONDITIONS)
    assert e5.compare_e5(results)["pairs"] == [{"left": "baseline", "right": "D"}]
    with pytest.raises(ValueError, match="Unexpected"):
        e5.compare_e5([("A", {**results[0][1], "task_id": "other"})])
