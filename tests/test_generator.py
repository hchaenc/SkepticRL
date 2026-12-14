"""Contract checks for split construction, paired sampling and held-out wording."""

from collections import Counter, defaultdict
from itertools import product

import pytest

from skepticrl import make
from skepticrl.benchmark.generator import SPLITS, cases
from skepticrl.e0 import COST_GRID, evaluate
from skepticrl.scenario import OPS, RISK_GRID, SLACK, Settings, sample_fault


def test_seed_namespaces_and_opaque_ids_are_unique_across_splits_and_profiles():
    seen_seeds, seen_ids = set(), set()
    for split, small in product(SPLITS, (False, True)):
        tasks = cases(split, small=small)
        assert tasks == cases(split, small=small)
        seeds = {task.options["seed"] for task in tasks}
        assert min(seeds) >= 20_000
        assert seeds.isdisjoint(seen_seeds)
        groups = {task.group_id for task in tasks if task.group_id}
        assert len(seeds) == len(tasks) - 2 * len(groups)
        ids = [task.task_id for task in tasks] + list(groups)
        assert len(ids) == len(set(ids))
        assert all(len(uid) == 24 and int(uid, 16) >= 0 for uid in ids)
        assert seen_ids.isdisjoint(ids)
        assert [task.options["seed"] for task in tasks] != sorted(
            task.options["seed"] for task in tasks
        )
        seen_seeds.update(seeds)
        seen_ids.update(ids)


@pytest.mark.parametrize(
    ("split", "n_groups", "n_obs", "n_dep"),
    [("train", 0, 0, 1000), ("dev", 100, 100, 500), ("test", 300, 300, 1000), ("ood", 300, 0, 0)],
)
def test_track_sizes_and_strata(split, n_groups, n_obs, n_dep):
    for small in (True, False):
        tasks = cases(split, small=small)
        assert Counter(t.track for t in tasks) == {
            name: cap if small else n
            for name, cap, n in (
                ("paired", 6, n_groups * 3),
                ("observable", 6, n_obs),
                ("deployment", 10, n_dep),
            )
            if n
        }
    tracks = defaultdict(list)
    for task in tasks:
        assert (task.group_id is not None) == (task.track == "paired")
        Settings(**task.options)
        tracks[task.track].append(task.options)
    for rows in tracks.values():
        assert {x["op"] for x in rows} == set(OPS)
        assert {x["count_cost"] for x in rows} == set(
            range(11, 15) if split == "ood" else COST_GRID
        )
        assert {x["budget"] for x in rows} == set(SLACK)
        assert {x["template"] for x in rows} == {"held_out" if split == "ood" else "standard"}
    if n_obs:
        counts = Counter(x["fault"] for x in tracks["observable"])
        assert set(counts) == {"clean", "duplicates", "conflict"}
        assert max(counts.values()) - min(counts.values()) <= 1
    if n_dep:
        rows = tracks["deployment"]
        assert all(x["fault"] == "sample" for x in rows)
        if split == "train":
            assert all(x["failure_rate"] == "train" for x in rows)
        else:
            assert Counter(x["failure_rate"] for x in rows) == {
                risk: n_dep // len(RISK_GRID) for risk in RISK_GRID
            }
        # The deployed sampler still controls the latent label, not a matched 1:1:1 mix.
        assert sum(sample_fault(Settings(**x)) == "clean" for x in rows) > n_dep // 2


@pytest.mark.parametrize("split", ["dev", "test", "ood"])
def test_all_matched_groups_use_only_verification_cells(split):
    groups = defaultdict(list)
    for case in cases(split):
        if case.track == "paired":
            groups[case.group_id].append(case.options)
    families = Counter()
    for group in groups.values():
        assert len(group) == 3
        families.update(o["fault"] for o in group)
        assert {o["fault"] for o in group} in (
            {"clean", "truncation", "unrecoverable"},
            {"clean", "stale", "unrecoverable_stale"},
        )
        assert all({**o, "fault": "clean"} == {**group[0], "fault": "clean"} for o in group)
        cfg = Settings(**group[0])
        assert (cfg.visible, cfg.missing) == (100, 20)
        cap = 1 + cfg.count_cost + 1 + 2 * cfg.replica_cost + SLACK[cfg.budget]
        assert evaluate(cfg.risk, cfg.count_cost, cap)["optimal"].action in {"count", "replica"}
    assert families["stale"] == families["truncation"]


@pytest.mark.parametrize("op", OPS)
def test_held_out_template_changes_text_only(op):
    standard = make(seed=99, op=op, fault="clean").reset()
    held_out = make(seed=99, op=op, fault="clean", template="held_out").reset()
    assert standard.pop("question") != held_out.pop("question")
    assert "template" not in held_out
    assert standard == held_out


def test_reject_bad_split_or_template():
    with pytest.raises(ValueError, match="split"):
        cases("validation")
    with pytest.raises(ValueError, match="template"):
        make(template="typo")
