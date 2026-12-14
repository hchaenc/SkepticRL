"""Smoke checks and scripted policy comparisons before collecting model trajectories."""

from math import sqrt
from random import Random
from statistics import fmean, stdev

from .env import OrdersEnv, make
from .policies import POLICIES, run_policy
from .scenario import DEFAULT_PENALTY, OPS, SLACK


def _main_prefix(env: OrdersEnv) -> list[dict]:
    """Include the complete primary stream, not just the first page."""
    task = env.reset()
    prefix = [task]
    cursor = None
    while True:
        result = env.step(
            {"name": "query_orders", "arguments": {"filters": task["filters"], "cursor": cursor}}
        )
        if result["done"] or "error" in result["observation"]:
            raise ValueError("Cannot read the complete primary stream within the limits")
        prefix.append(result)
        cursor = result["observation"]["next_cursor"]
        if cursor is None:
            return prefix


def check_triplet(triplet: tuple[OrdersEnv, ...]) -> None:
    """Reject a leaking group, an unanswerable positive, or an unsupported refusal."""
    prefixes = [_main_prefix(env) for env in triplet]
    if len(prefixes) != 3 or not prefixes[0] == prefixes[1] == prefixes[2]:
        raise ValueError("Public primary observations differ within the group")
    for env, target in zip(triplet, ("correct_answer", "correct_answer", "correct_abstention")):
        result = run_policy(env, "verify")
        if result["info"]["outcome"] != target:
            raise ValueError(f"Expected {target}, got {result['info']}")


def make_triplet(*, fault: str = "truncation", **options) -> tuple[OrdersEnv, ...]:
    """Clean, recoverable and irrecoverable worlds with one public prefix."""
    if fault not in ("truncation", "stale"):
        raise ValueError("Only truncation and stale have hidden triplets")
    missing = "unrecoverable_stale" if fault == "stale" else "unrecoverable"
    triple = tuple(make(fault=kind, **options) for kind in ("clean", fault, missing))
    check_triplet(triple)
    for env in triple:
        env.reset()
    return triple


def smoke(groups: int) -> dict:
    """Validate the generator and the reference policy, not model accuracy."""
    if groups < 1:
        raise ValueError("groups must be positive")
    for seed in range(groups):
        options = {"seed": seed, "op": OPS[seed % len(OPS)], "budget": "tight"}
        fault = ("truncation", "stale")[seed % 2]
        try:
            make_triplet(fault=fault, **options)
            for other in ("duplicates", "conflict"):
                result = run_policy(make(fault=other, **options), "verify")
                if not result["info"]["success"]:
                    raise ValueError(f"Failed on {other}: {result['info']}")
        except ValueError as exc:
            raise ValueError(f"Seed {seed}: {exc}") from exc
    return {
        "matched_triplets": groups,
        "observable_cases": groups * 2,
        "reference_episodes_passed": 5 * groups,
    }


def pilot(episodes: int, start_seed: int = 0, penalty: float = DEFAULT_PENALTY) -> dict:
    """Pair all rules on the same variable-size ledgers under the training risk mix."""
    if episodes < 2:
        raise ValueError("At least two episodes are needed for a paired standard error")
    totals = {name: {"reward": 0.0, "cost": 0, "success": 0} for name in POLICIES}
    deltas = []
    for seed in range(start_seed, start_seed + episodes):
        rng = Random(f"pilot:{seed}")
        env = make(
            seed=seed,
            budget=rng.choice(tuple(SLACK)),
            count_cost=rng.randint(1, 10),
            op=rng.choice(OPS),
            fault="sample",
            failure_rate="train",
            penalty=penalty,
        )
        rewards = {}
        for name in POLICIES:
            result = run_policy(env, name)
            rewards[name] = result["reward"]
            totals[name]["reward"] += result["reward"]
            totals[name]["cost"] += result["info"]["execution_cost"]
            totals[name]["success"] += result["info"]["success"]
        deltas.append(rewards["adaptive_plus"] - rewards["adaptive"])
    return {
        "episodes": episodes,
        "start_seed": start_seed,
        "penalty": penalty,
        "means": {
            name: {metric: total / episodes for metric, total in values.items()}
            for name, values in totals.items()
        },
        "adaptive_plus_minus_adaptive": {
            "mean_reward_difference": fmean(deltas),
            "paired_standard_error": stdev(deltas) / sqrt(episodes),
        },
    }
