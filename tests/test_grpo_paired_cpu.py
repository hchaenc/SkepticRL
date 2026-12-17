"""CPU sensitivity checks with small, isolated fixture sets."""

import json

import pytest

from skepticrl.training import grpo_paired_cpu as cpu


def test_unpaired_vs_weighted_contrast_at_fixed_budget(monkeypatch):
    # First 16 clean, next 16 faulty. Paired contrast is always .75*(-1) + .25*3.
    def fixture(seed):
        actual = "clean" if seed < cpu._START + 16 else "stale"
        return cpu._Task(seed, 0.25, -1, 3, actual, "stale")

    monkeypatch.setattr(cpu, "_TASKS", 32)
    monkeypatch.setattr(cpu, "_fixture", fixture)
    result = cpu.compare()
    assert result == cpu.compare()
    assert result["attempts_per_window"] == 128
    assert "task_id" not in json.dumps(result, allow_nan=False)
    designs = result["designs"]
    assert designs["original_16x8"]["scripted_contrast"] == {
        "mean": 1,
        "window_sample_variance": 8,
    }
    for name, design in designs.items():
        size = design["attempts_per_branch"]
        paired = name != "original_16x8"
        width = design["tasks_per_window"]
        assert width * size * (2 if paired else 1) == 128
        assert width * design["windows"] == 32
        assert design["fault_tasks"] == (32 if paired else 16)
        if paired:
            assert design["scripted_contrast"] == {
                "mean": 0,
                "window_sample_variance": 0,
            }
        for q in (0.5, 0.95):
            stats = design["by_check_probability"][str(q)]
            assert stats["iid_probability_both_in_branch"] == pytest.approx(
                1 - q**size - (1 - q) ** size
            )
            counts = stats["distinct_mixed_tasks"]
            assert counts["either"]["count"] <= 32
            assert counts["either"]["mean_per_window"] <= width


def test_deduplicated_mixed_tasks_and_tied_branch_weight(monkeypatch):
    tasks = [cpu._Task(i, 0.25, -1, 3, "clean", "stale") for i in range(32)]
    # Clean always count, fault always direct. No within-branch variation.
    monkeypatch.setattr(cpu, "_checks", lambda seed, name, size, q: size if name == "clean" else 0)
    stats = cpu._coverage(tasks, True, 4, 16, 0.5)
    assert stats["distinct_mixed_tasks"]["either"]["count"] == 0
    assert stats["route_sampled_contrast"]["mean"] == 0
    # Every fault branch mixed, only the first half of clean branches mixed.
    monkeypatch.setattr(
        cpu,
        "_checks",
        lambda seed, name, size, q: 2 if name == "fault" or seed < 16 else 0,
    )
    stats = cpu._coverage(tasks, True, 4, 16, 0.5)
    counts = stats["distinct_mixed_tasks"]
    assert counts["either"]["count"] == counts["fault"]["count"] == 32
    assert counts["clean"]["count"] == 16
    # Second window retains the .25 weight and divides by E[k(4-k)]=3.
    assert stats["route_sampled_contrast"] == {
        "mean": 0.5,
        "window_sample_variance": 0.5,
    }


def test_fixture_uses_real_grader_and_only_public_history(monkeypatch):
    row = cpu._fixture(cpu._START)
    assert row.clean_delta < 0 < row.fault_delta
    assert row.subtype in {
        "stale",
        "truncation",
        "unrecoverable",
        "unrecoverable_stale",
    }
    monkeypatch.setattr(cpu, "_prefix", lambda opts, fault: [{"failure_rate": row.risk}, fault])
    with pytest.raises(ValueError, match="public decision history"):
        cpu._fixture(cpu._START)
