"""Offline route and hidden-world sensitivity checks. No policy inference or RL tasks."""

from collections import Counter
from dataclasses import dataclass
from random import Random
from statistics import fmean, variance

from ..scenario import Settings, sample_fault
from .grpo_break_even import _replay
from .grpo_paired_rollout import fault_for
from .grpo_short_audit import _prefix
from .sampling import _case

_START = 9_000_000
_TASKS = 512
_BUDGET = 128


@dataclass(frozen=True)
class _Task:
    seed: int
    risk: float
    clean_delta: float
    fault_delta: float
    drawn: str
    subtype: str

    def branches(self, paired):
        p = self.risk if paired else float(self.drawn != "clean")
        return [
            (name, weight, delta)
            for name, weight, delta in (
                ("clean", 1 - p, self.clean_delta),
                ("fault", p, self.fault_delta),
            )
            if weight
        ]


def _fixture(seed):
    options = _case("rl", seed, seed).options
    cfg = Settings(**options)
    drawn, subtype = sample_fault(cfg), fault_for(cfg)
    # Both methods use the same conditional subtype stream for a given seed.
    if subtype == "clean" or drawn not in ("clean", subtype):
        raise ValueError("Conditional and natural Train draws disagree")
    history = _prefix(options, "clean")
    if history[0]["failure_rate"] != cfg.risk or history != _prefix(options, subtype):
        raise ValueError("Hidden branch changed the public decision history")

    def delta(fault):
        count = _replay(options, fault, "count")["reward"]
        direct = _replay(options, fault, "direct")["reward"]
        return count - direct

    return _Task(seed, cfg.risk, delta("clean"), delta(subtype), drawn, subtype)


def _stats(values, width):
    means = [fmean(values[i : i + width]) for i in range(0, len(values), width)]
    return {"mean": fmean(means), "window_sample_variance": variance(means)}


def _checks(seed, name, size, q):
    # Share uniforms across designs. Separate streams for each task and world.
    rng = Random(f"grpo-cpu:{seed}:{name}")
    return sum(rng.random() < q for _ in range(size))


def _coverage(tasks, paired, size, width, q):
    mixed = Counter()
    sampled = []
    for task in tasks:
        represented = False
        total = 0.0
        for name, weight, delta in task.branches(paired):
            k = _checks(task.seed, name, size, q)
            if 0 < k < size:
                mixed[name] += 1
                represented = True
            # With IID Bernoulli routes E[k(K-k)] = K(K-1)q(1-q).
            # Normalize the centered reward/choice covariance into reward units.
            # A single-route branch contributes zero and keeps its original weight.
            total += weight * delta * k * (size - k) / (size * (size - 1) * q * (1 - q))
        mixed["either"] += represented
        sampled.append(total)
    return {
        "iid_probability_both_in_branch": 1 - q**size - (1 - q) ** size,
        "distinct_mixed_tasks": {
            key: {
                "count": mixed[key],
                "mean_per_window": mixed[key] * width / len(tasks),
            }
            for key in ("clean", "fault", "either")
        },
        "route_sampled_contrast": _stats(sampled, width),
    }


def _design(tasks, *, paired, size):
    width = _BUDGET // ((2 if paired else 1) * size)
    if len(tasks) % width or len(tasks) < 2 * width:
        raise ValueError("Expected at least two complete CPU windows")
    contrasts = [
        sum(weight * delta for _, weight, delta in task.branches(paired)) for task in tasks
    ]
    return {
        "windows": len(tasks) // width,
        "tasks_per_window": width,
        "attempts_per_branch": size,
        "fault_tasks": sum(paired or t.drawn != "clean" for t in tasks),
        "scripted_contrast": _stats(contrasts, width),
        "by_check_probability": {
            str(q): _coverage(tasks, paired, size, width, q) for q in (0.5, 0.95)
        },
    }


def compare():
    """Compare disjoint consecutive windows of the same ordered CPU fixture pool."""
    tasks = [_fixture(seed) for seed in range(_START, _START + _TASKS)]
    return {
        "schema": "orders-grpo-paired-cpu-v1",
        "fixture_seed_start": _START,
        "matched_prefixes": len(tasks),
        "conditional_subtypes": dict(Counter(t.subtype for t in tasks)),
        "attempts_per_window": _BUDGET,
        "contrast": "scripted_count_first_minus_direct",
        "scope": "CPU fixtures. Fixed routes and independent simulated choices. No model gradients.",
        "designs": {
            "original_16x8": _design(tasks, paired=False, size=8),
            "paired_16x4x2": _design(tasks, paired=True, size=4),
            "paired_8x8x2": _design(tasks, paired=True, size=8),
        },
    }
