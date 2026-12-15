"""Check the candidate design, accepted schedule and loss audit without a model server."""

import json
import sys
from collections import Counter
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import pytest

from skepticrl.benchmark.generator import SPLITS, cases
from skepticrl.benchmark.store import check_isolation
from skepticrl.cli import main
from skepticrl.scenario import PAGE_SIZE, Settings, sample_fault
from skepticrl.training import mix, mix_report, plan_cases
from skepticrl.training.mix import STREAMS, mix_case, quotas, slots

ROOT = Path(__file__).resolve().parents[1]


def test_accepted_slots_repeat_in_shuffled_blocks_and_preserve_prefix():
    targets = quotas(2000)
    assert targets == {
        "standard_calibrated": 1000,
        "standard_balanced": 400,
        "verify": 300,
        "freshness": 300,
    }
    order = list(slots(2000))
    assert order[:120] == list(slots(120))
    assert Counter(order) == targets
    assert order[:20] != order[20:40]
    for start in range(0, 2000, 20):
        assert Counter(order[start : start + 20]) == quotas(20)


def test_isolation_includes_replacements_and_original_ranges():
    plans = {split: cases(split) for split in SPLITS}
    for mode in ("sft", "rl"):
        plans[mode] = plan_cases(mode, 2000) + plan_cases(mode, 1, offset=999_999)
    for stream in STREAMS:
        plans[stream] = [mix_case(stream, i) for i in (*range(100), 239_999)]
        assert all(case.track == "sft" and case.group_id is None for case in plans[stream])
    check_isolation(plans)


def test_calibrated_stream_preserves_risk_draw_and_requested_base_pages():
    for start in range(0, 300, 3):
        pages = []
        for i in range(start, start + 3):
            opts = mix_case("standard_calibrated", i).options
            cfg = Settings(**opts)
            default = Settings(seed=cfg.seed, failure_rate="train")
            assert cfg.fault == "sample" and cfg.failure_rate == "train"
            assert cfg.risk == default.risk and sample_fault(cfg) == sample_fault(default)
            assert 1 <= cfg.missing <= PAGE_SIZE
            pages.append(ceil(cfg.visible / PAGE_SIZE))
        assert sorted(pages) == [1, 2, 3]


@pytest.mark.parametrize("stream", ["standard_balanced", "verify", "freshness"])
def test_balanced_streams_preserve_skill_scenarios(stream):
    rows = [mix_case(stream, i).options for i in range(120)]
    counts = Counter(o["fault"] for o in rows)
    assert counts == {
        "clean": 40,
        "unrecoverable": 20,
        "unrecoverable_stale": 20,
        "truncation": 10,
        "stale": 10,
        "duplicates": 10,
        "conflict": 10,
    }
    for i in range(0, len(rows), 3):
        triple = rows[i : i + 3]
        for field in ("op", "failure_rate", "budget", "count_cost"):
            assert len({r[field] for r in triple}) == 1
        assert sum(r["fault"] == "clean" for r in triple) == 1
        assert sum(r["fault"].startswith("unrecoverable") for r in triple) == 1


@pytest.mark.parametrize("size", [True, 0, -20, 20.0, 119, 480_020])
def test_invalid_target(size):
    with pytest.raises(ValueError):
        quotas(size)


@pytest.mark.parametrize(
    "stream,index",
    [("other", 0), ("verify", True), ("freshness", -1), ("standard_calibrated", 240_000)],
)
def test_invalid_stream_index(stream, index):
    with pytest.raises(ValueError):
        mix_case(stream, index)


def test_preview_skips_replay_and_never_writes(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mix.store, "_audit", lambda *_: pytest.fail("unexpected replay"))
    monkeypatch.setattr(sys, "argv", ["skepticrl", "sft-mix"])
    main()
    preview = json.loads(capsys.readouterr().out)
    assert "probe" not in preview and not list(tmp_path.iterdir())
    published = json.loads((ROOT / "docs/data/sft-mix.json").read_text())
    full = published.pop("probe")
    assert preview == published
    assert preview["accepted_targets"] == quotas(2000)
    for name, target in quotas(2000).items():
        assert full["by_stream"][name]["accepted"]["n"] == target
    streams = preview["initial_candidates"]
    assert sorted(streams["standard_calibrated"]["base_pages"].values()) == [333, 333, 334]
    assert "sample" not in streams["standard_calibrated"]["faults"]
    cells = streams["freshness"]["stale_pairs_by_band_and_base_pages"]
    assert all(n > 0 for band in cells.values() for n in band.values())
    with pytest.raises(ValueError, match="exceed"):
        mix_report.mix_report(20, probe=40)


def test_candidate_exhaustion_never_switches_stream_or_retries_a_case(monkeypatch):
    first = next(slots(20))
    seen = []

    def reject(i, record, lesson):
        seen.append((i, record["task_id"], lesson))
        return {"admissible": False}, SimpleNamespace(trace=[])

    monkeypatch.setattr(mix, "screen", reject)
    monkeypatch.setattr(mix.store, "_audit", lambda batch: mix.store.encode(batch[0]))
    with pytest.raises(ValueError, match="reserve exhausted"):
        list(mix.screened_mix(20))
    assert seen == [
        (i, mix_case(first, i).task_id, STREAMS[first].lesson) for i in range(4 * quotas(20)[first])
    ]


def test_probe_replays_both_standard_streams_and_audits_message_weights(
    monkeypatch, tmp_path, capsys
):
    seen, selected = Counter(), []
    prompts = set()

    def watch(size):
        for row, demo in mix.screened_mix(size):
            name = row["stream"]
            assert row["index"] == seen[name]
            case = mix_case(name, seen[name])
            assert row["task_id"] == case.task_id
            assert row["lesson"] == STREAMS[name].lesson
            seen[name] += 1
            if name == "standard_calibrated":
                assert row["fault"] == sample_fault(Settings(**case.options))
                assert ("direct_answer" in row["eligible"]) == (row["fault"] == "clean")
            if row["lesson"] == "standard":
                prompts.add(demo.messages[0]["content"])
            if row["selected"]:
                selected.append(name)
                assert row["success"] and row["clean_calls"]
                assert row["execution_cost"] <= 2 * row["verify_cost"]
            yield row, demo

    monkeypatch.setattr(mix_report, "screened_mix", watch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["skepticrl", "sft-mix", "--probe", "120"])
    main()
    raw = capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    assert selected == list(slots(120)) and seen.total() > len(selected)
    assert len(prompts) == 1
    assert all(key not in raw for key in ('"seed"', '"messages"', '"task_id"', '"trace"'))
    stats = json.loads(raw)["probe"]
    assert stats["attempted"] == {"n": 126, "direct": 35, "check": 91}
    assert stats["accepted"] == {"n": 120, "direct": 29, "check": 91}
    assert stats["message_weight_sums"]["all"] == {
        "full": 772,
        "selective": 686,
        "weighted": 703.2,
    }
    assert all(stats["skills"].values())
    assert stats["accepted"]["direct"] == stats["skills"]["direct_answer"]
    for label in ("optional_direct", "optional_check"):
        mass = stats["message_weight_sums"][label]
        assert mass["full"] > 0 and mass["selective"] == 0
        assert mass["weighted"] == pytest.approx(0.2 * mass["full"])
