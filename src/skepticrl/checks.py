"""Smoke checks for paired worlds, before collecting any model trajectories."""

from .env import OrdersEnv, make
from .policies import run_policy
from .scenario import OPS


def _main_prefix(env: OrdersEnv) -> list[dict]:
    """Include the complete primary stream, not just the first page."""
    task = env.reset()
    prefix = [task]
    cursor = None
    while True:
        result = env.step(
            {"name": "query_orders", "arguments": {"filters": task["filters"], "cursor": cursor}}
        )
        if result["done"]:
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
