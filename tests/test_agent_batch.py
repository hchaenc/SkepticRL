"""Frozen Dev selection and resumable offline inference."""

import gzip
import json
from collections import Counter
from dataclasses import replace

import pytest

from skepticrl.agents.batch import RunConfig, evaluate_agents, pilot_cases
from skepticrl.agents.prompts import PROMPTS
from skepticrl.benchmark.generator import cases
from skepticrl.models.base import BackendError
from skepticrl.models.mock import MockBackend
from skepticrl.scenario import RISK_GRID


def test_pilot_keeps_dev_order_complete_triplets_and_fixed_quotas():
    records = [vars(case) for case in cases("dev")]
    pilot = pilot_cases(records)
    ids = {r["task_id"] for r in pilot}
    assert len(ids) == 100
    assert pilot == [r for r in records if r["task_id"] in ids]
    paired = [r for r in pilot if r["track"] == "paired"]
    groups = Counter(r["group_id"] for r in paired)
    assert len(groups) == 10 and set(groups.values()) == {3}
    faults = Counter(r["options"]["fault"] for r in paired)
    assert faults["truncation"] == faults["stale"] == 5
    observable = [r["options"]["fault"] for r in pilot if r["track"] == "observable"]
    assert Counter(observable) == {"clean": 6, "conflict": 7, "duplicates": 7}
    risks = [r["options"]["failure_rate"] for r in pilot if r["track"] == "deployment"]
    assert Counter(risks) == {risk: 5 for risk in RISK_GRID}
    with pytest.raises(ValueError, match="full Dev"):
        pilot_cases([vars(case) for case in cases("dev", small=True)])


def _rows(report):
    return [
        json.loads(line) for line in (report.parent / "episodes.jsonl").read_bytes().splitlines()
    ]


def test_smoke_shares_sampling_seeds_across_prompts_and_siblings(tmp_path, monkeypatch):
    original = MockBackend.generate
    seeds = []

    def record(self, messages, *args, **kwargs):
        if len(messages) == 2:
            seeds.append(kwargs["seed"])
        return original(self, messages, *args, **kwargs)

    monkeypatch.setattr(MockBackend, "generate", record)
    report = evaluate_agents(tmp_path, RunConfig(traces=True), resamples=0)
    cohort = cases("dev", small=True)
    expected = [(p, c.task_id) for p in PROMPTS for c in cohort]
    assert len(cohort) == 22
    assert [(r["policy"], r["task_id"]) for r in _rows(report)] == expected
    with gzip.open(report.parent / "traces.jsonl.gz", "rt") as stream:
        assert [(r["policy"], r["task_id"]) for r in map(json.loads, stream)] == expected
    by_unit = {}
    for case, seed in zip(cohort * len(PROMPTS), seeds, strict=True):
        assert by_unit.setdefault(case.group_id or case.task_id, seed) == seed
    assert len(by_unit) == len(set(seeds)) == 18
    assert not set(seeds).intersection(c.options["seed"] for c in cohort)


def test_interrupted_resume_matches_fresh_run_without_repeating_finished_tasks(
    tmp_path, monkeypatch
):
    original = MockBackend.generate
    starts = []

    def interrupt(self, messages, *args, **kwargs):
        if len(messages) == 2:
            starts.append(kwargs["seed"])
        elif len(starts) == 4:
            raise BackendError("temporary failure")
        return original(self, messages, *args, **kwargs)

    monkeypatch.setattr(MockBackend, "generate", interrupt)
    cfg = RunConfig(prompt="standard")
    with pytest.raises(BackendError, match="resume"):
        evaluate_agents(tmp_path, cfg, resamples=0)
    saved = {p: p.read_bytes() for p in tmp_path.rglob("checkpoints/standard/*.json")}
    assert len(saved) == 3 and not list(tmp_path.rglob("run.json"))

    resumed = evaluate_agents(tmp_path, replace(cfg, workers=2), resamples=0)
    assert len(starts) == 23  # 22 finished tasks plus one interrupted attempt.
    assert all(p.read_bytes() == data for p, data in saved.items())
    fresh = evaluate_agents(tmp_path, replace(cfg, run_id="fresh"), resamples=0)
    actual, expected = _rows(resumed), _rows(fresh)
    for row in actual + expected:
        row.pop("latency_ms")
    assert actual == expected

    def no_inference(*args, **kwargs):
        pytest.fail("A complete checkpoint must not trigger another model call")

    monkeypatch.setattr(MockBackend, "generate", no_inference)
    assert evaluate_agents(tmp_path, cfg, resamples=0) == resumed


def test_fail_closed_on_configuration_drift_or_corrupt_checkpoint(tmp_path):
    cfg = RunConfig(prompt="verify")
    report = evaluate_agents(tmp_path, cfg, resamples=0)
    for changed in (
        replace(cfg, seed=43),
        replace(cfg, max_tokens=256),
        replace(cfg, traces=True),
        replace(cfg, format_retries=0),
        replace(cfg, format_retries=1),
    ):
        with pytest.raises(ValueError, match="configuration"):
            evaluate_agents(tmp_path, changed, resamples=0)
    file = next(tmp_path.rglob("checkpoints/verify/*.json"))
    checkpoint = json.loads(file.read_bytes())
    checkpoint["item"]["row"]["reward"] = 999
    file.write_text(json.dumps(checkpoint))
    before = _rows(report)
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate_agents(tmp_path, cfg, resamples=0)
    assert _rows(report) == before


def test_protocol_and_retry_instructions_invalidate_completed_checkpoints(tmp_path, monkeypatch):
    from skepticrl.agents import batch

    cfg = RunConfig(prompt="verify")
    report = evaluate_agents(tmp_path, cfg, resamples=0)
    original = report.read_bytes()
    for name, value in (("PROTOCOL", "orders-agent-v1"), ("RETRY_INSTRUCTION", "changed")):
        with monkeypatch.context() as patch:
            patch.setattr(batch, name, value)
            with pytest.raises(ValueError, match="configuration"):
                evaluate_agents(tmp_path, cfg, resamples=0)
    assert report.read_bytes() == original
