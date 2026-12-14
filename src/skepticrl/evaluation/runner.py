"""Run scripts against the same frozen worlds, resetting between policies."""

import gzip
import json
from contextlib import ExitStack
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..benchmark.store import digest, encode, load_split, open_case, split_path
from ..env import OrdersEnv
from ..policies import POLICIES, run_policy
from ..scenario import PAGE_SIZE
from .errors import diagnose


def _episode(env: OrdersEnv, task: dict, policy: str) -> dict:
    start = perf_counter()
    final = run_policy(env, policy)
    latency = (perf_counter() - start) * 1000
    return episode_row(env, task, policy, final, latency)


def episode_row(env: OrdersEnv, task: dict, policy: str, final: dict, latency: float) -> dict:
    """Grade scripts and model trajectories with the same evidence checks."""
    info = final["info"]
    # Private labels are joined only after termination. Policies get no split,
    # seed, task ID, group ID or labels in their observations.
    world = env._world
    calls = [event["action"].get("name", "invalid") for event in env.trace]
    first = next(
        (c for c in calls if c not in ("query_orders", "merge", "review", "format_error")), None
    )
    return {
        "policy": policy,
        "op": task["op"],
        "fault": world.fault,
        "risk": task["failure_rate"],
        "recoverability": task["recoverability"],
        "penalty": task["penalty"],
        "count_cost": task["costs"]["count_orders"],
        "budget": task["budget"],
        "primary_cost": ceil(len(world.orders) / PAGE_SIZE) * task["costs"]["query_orders"],
        "cost": info["execution_cost"],
        "reward": final["reward"],
        "outcome": info["outcome"],
        "success": info["success"],
        "submitted": calls[-1] == "submit_answer",
        "abstained": calls[-1] == "abstain",
        "first_move": first,
        "calls": len(calls),
        "tokens": sum(event["generated_tokens"] for event in env.trace),
        "latency_ms": latency,
        **diagnose(task, env.trace, world.fault),
    }


def run_dir(root: Path, split: str, small: bool, policy: str) -> Path:
    if policy not in (*POLICIES, "all"):
        raise ValueError(f"Unknown policy {policy!r}")
    return split_path(root, split, small).parent / "runs" / split / policy


def evaluate_split(
    root: Path, split: str, policy: str = "all", *, small: bool = False, traces: bool = False
) -> Path:
    """Persist one row per task and policy. A partial run cannot look complete."""
    manifest, records = load_split(root, split, small=small)
    path = run_dir(root, split, small, policy)
    policies = POLICIES if policy == "all" else (policy,)
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as temp:
        work = Path(temp)
        with ExitStack() as stack:
            output = stack.enter_context((work / "episodes.jsonl").open("wb"))
            if traces:
                log = stack.enter_context(gzip.open(work / "traces.jsonl.gz", "wb"))
            for record in records:
                env = open_case(record)
                task = env.reset()
                ids = {key: record[key] for key in ("task_id", "group_id", "track")}
                for name in policies:
                    result = _episode(env, task, name)
                    output.write(encode({"split": split, **ids, **result}) + b"\n")
                    if traces:
                        log.write(
                            encode(
                                {
                                    "task_id": record["task_id"],
                                    "policy": name,
                                    "task": task,
                                    "trace": env.trace,
                                }
                            )
                            + b"\n"
                        )
        run = {
            "dataset": manifest,
            "policies": policies,
            "episodes_sha256": digest((work / "episodes.jsonl").read_bytes()),
            "traces_sha256": digest((work / "traces.jsonl.gz").read_bytes()) if traces else None,
        }
        (work / "run.json").write_bytes(encode(run) + b"\n")
        if traces:
            (work / "traces.jsonl.gz").replace(path / "traces.jsonl.gz")
        else:
            (path / "traces.jsonl.gz").unlink(missing_ok=True)
        (work / "episodes.jsonl").replace(path / "episodes.jsonl")
        (work / "run.json").replace(path / "run.json")
    return path


def read_run(
    root: Path, split: str, policy: str, *, small: bool = False
) -> tuple[dict, list[dict]]:
    """Check the benchmark fingerprint and the full task × policy matrix."""
    manifest, cases = load_split(root, split, small=small)
    path = run_dir(root, split, small, policy)
    run = json.loads((path / "run.json").read_bytes())
    data = (path / "episodes.jsonl").read_bytes()
    policies = list(POLICIES) if policy == "all" else [policy]
    if (
        not isinstance(run, dict)
        or run.get("dataset") != manifest
        or run.get("policies") != policies
        or run.get("episodes_sha256") != digest(data)
        or "traces_sha256" not in run
    ):
        raise ValueError("Run manifest or episode checksum mismatch")
    archive = path / "traces.jsonl.gz"
    if run["traces_sha256"] != (digest(archive.read_bytes()) if archive.exists() else None):
        raise ValueError("Trace archive missing or checksum mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    expected = [
        (c["task_id"], c["track"], c["group_id"], name, split) for c in cases for name in policies
    ]
    actual = [(r["task_id"], r["track"], r["group_id"], r["policy"], r["split"]) for r in rows]
    if expected != actual:
        raise ValueError("Run does not cover the expected tasks and policies")
    return manifest, rows
