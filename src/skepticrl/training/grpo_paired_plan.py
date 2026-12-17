"""Frozen Week 4C design. Runtime fields are derived separately from the public plan."""

from collections import Counter

from ..benchmark.store import digest, encode
from ..scenario import Settings
from . import grpo_pilot as pilot
from . import grpo_short as short
from .grpo_schedule import band, schedule
from .sampling import plan_cases

START = 110
UPDATES = 3
TASKS = 16
PER_BRANCH = 4


def plan():
    """Reserve fresh public tasks in natural order, without sampling their hidden faults."""
    if START != schedule("b")["next_unused_index"]:
        raise ValueError("Unexpected short-run reservation")
    cases = plan_cases("rl", TASKS * UPDATES, offset=START)
    settings = [Settings(**case.options) for case in cases]
    if any(cfg.fault != "sample" or cfg.failure_rate != "train" for cfg in settings):
        raise ValueError("Expected calibrated Train stream")
    windows = [settings[i : i + TASKS] for i in range(0, len(cases), TASKS)]
    counts = [dict(Counter(band(cfg.risk) for cfg in window)) for window in windows]
    if any("low" not in c for c in counts):
        raise ValueError("Cannot monitor low-risk direct submissions")
    prior = pilot.plan("smoke")
    inherited = (
        "base",
        "revision",
        "initial_full_tensors",
        "start_update",
        "seed",
        "optimizer",
        "schedule",
        "max_grad_norm",
        "beta",
        "epsilon",
    )
    return {
        "schema": "orders-grpo-paired-design-v1",
        "split": "train",
        **{k: prior[k] for k in inherited},
        "learning_rate": 2e-6,
        "warmup_steps": 0,
        "weight_decay": 0.0,
        "selection": "natural",
        "start_index": START,
        "next_unused_index": START + len(cases),
        "cases_sha256": digest(encode(cases)),
        "max_updates": UPDATES,
        "tasks_per_update": TASKS,
        "risk_counts": counts,
        "sampling": {**prior["sampling"], "group_size": PER_BRANCH},
        "attempts_per_task": 2 * PER_BRANCH,
        "max_attempts": 2 * PER_BRANCH * len(cases),
        "branches": ["clean", "conditional_fault"],
        "fault_distribution": "sample_fault_given_failure",
        "branch_weights": ["1-p", "p"],
        "advantage": "reward_minus_branch_mean",
        "branch_token_divisor": PER_BRANCH * prior["sampling"]["max_generation_tokens"],
        "tie_handling": "zero_branch_keep_weight_and_task_denominator",
        "monitor": short.protocol(),
        "advance": {
            "require_all_updates_and_no_alarms": True,
            "gap_order_strict": ["before", "step_2", "step_3"],
            "require_reload_reproduction": True,
            "no_drop_vs_before": ["recoveries", "valid_refusals"],
        },
    }


def runtime_plan():
    """Add the common trainer fields without changing the public design."""
    spec = plan()
    return {
        **spec,
        "mode": "paired",
        "indices": list(range(spec["start_index"], spec["next_unused_index"])),
        "windows": [spec["tasks_per_update"]] * spec["max_updates"],
        "rollouts": spec["max_attempts"],
        "control_indices": [],
        "rollout_seed_rule": "grpo-paired-v1",
    }
