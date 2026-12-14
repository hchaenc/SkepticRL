"""Training cases stay reproducible, separate from evaluation and private to the driver."""

from collections import Counter, defaultdict
from math import ceil

import pytest

from skepticrl import make, run_policy
from skepticrl.benchmark.generator import SPLITS, cases
from skepticrl.benchmark.store import check_isolation
from skepticrl.checks import make_triplet
from skepticrl.e0 import COST_GRID
from skepticrl.scenario import OPS, PAGE_SIZE, RISK_GRID, SLACK, Settings, sample_fault
from skepticrl.training import plan_cases


def test_sft_balances_outcomes_and_public_conditions():
    plan = plan_cases("sft", 360)
    groups = defaultdict(list)
    shapes = defaultdict(Counter)
    for case in plan:
        options = case.options
        fault = options["fault"]
        family = "recoverable"
        if fault == "clean":
            family = "clean"
        elif fault.startswith("unrecoverable"):
            family = "unrecoverable"
        groups[family].append(options)
        shapes[fault][ceil(options["visible"] / PAGE_SIZE)] += 1
    assert {key: len(rows) for key, rows in groups.items()} == {
        "clean": 120,
        "recoverable": 120,
        "unrecoverable": 120,
    }
    assert set(shapes) == {
        "clean",
        "truncation",
        "stale",
        "duplicates",
        "conflict",
        "unrecoverable",
        "unrecoverable_stale",
    }
    for shape in shapes.values():
        assert set(shape) == {1, 2, 3} and len(set(shape.values())) == 1
    for rows in groups.values():
        assert len(set(Counter(o["fault"] for o in rows).values())) == 1
        for key, levels in (
            ("op", OPS),
            ("budget", SLACK),
            ("count_cost", COST_GRID),
            ("failure_rate", RISK_GRID),
        ):
            assert Counter(o[key] for o in rows) == {value: 120 // len(levels) for value in levels}


def test_hidden_sft_cases_do_not_reveal_branch_in_primary_pages_or_budget():
    hidden = {"clean", "truncation", "stale", "unrecoverable", "unrecoverable_stale"}
    for case in plan_cases("sft", 12):
        options = case.options.copy()
        fault = options.pop("fault")
        if fault in hidden:
            # Checks exact equality of the public tasks and all primary reads.
            make_triplet(fault="stale" if "stale" in fault else "truncation", **options)


def test_rl_preserves_the_calibrated_sampler_for_every_seed():
    plan = plan_cases("rl", 300)
    for i, case in enumerate(plan):
        opts = case.options
        assert opts["seed"] == 2_000_000 + i
        assert opts["fault"] == "sample" and opts["failure_rate"] == "train"
        assert {"visible", "missing"}.isdisjoint(opts)
        cfg = Settings(**opts)
        default = Settings(seed=opts["seed"], failure_rate="train")
        assert cfg.risk == default.risk
        assert sample_fault(cfg) == sample_fault(default)


@pytest.mark.parametrize("mode", ["sft", "rl"])
def test_training_scenarios_are_solvable_without_leaking_private_labels(mode):
    for case in plan_cases(mode, 36):
        assert case.group_id is None and case.track == mode
        assert len(bytes.fromhex(case.task_id)) == 12
        env = make(**case.options)
        task = env.reset()
        assert {
            "seed",
            "task_id",
            "track",
            "fault",
            "group_id",
            "visible",
            "missing",
            "answer",
        }.isdisjoint(task)
        assert run_policy(env, "verify")["info"]["success"]
        assert all("error" not in event["observation"] for event in env.trace)


def test_disjoint_training_and_benchmark_seeds():
    plans = {
        f"{split}-{small}": cases(split, small=small) for split in SPLITS for small in (True, False)
    }
    for mode, base in [("sft", 1_000_000), ("rl", 2_000_000)]:
        plans[mode] = plan_cases(mode, 90) + plan_cases(mode, 1, offset=999_999)
        assert plans[mode][0].options["seed"] == base
        assert plans[mode][-1].options["seed"] == base + 999_999
    check_isolation(plans)


@pytest.mark.parametrize("mode", ["sft", "rl"])
def test_slices_match_one_pass_even_inside_a_block(mode):
    assert plan_cases(mode, 137) == plan_cases(mode, 17) + plan_cases(mode, 120, offset=17)
    assert plan_cases(mode, 4, offset=999_996)[-1:] == plan_cases(mode, 1, offset=999_999)


@pytest.mark.parametrize(
    "mode,n,offset",
    [
        ("dev", 8, 0),
        ([], 8, 0),
        ("sft", 0, 1),
        ("rl", -1, 0),
        ("rl", 2, -1),
        ("sft", True, 0),
        ("sft", 2, False),
        ("sft", 1.0, 0),
        ("rl", 1, 1.0),
        ("sft", 2, 999_999),
        ("rl", 1, 1_000_000),
    ],
)
def test_invalid_inputs(mode, n, offset):
    with pytest.raises(ValueError):
        plan_cases(mode, n, offset=offset)
