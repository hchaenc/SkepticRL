"""Build and verify immutable split manifests without distributing SQL databases."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..checks import check_triplet
from ..env import OrdersEnv, make
from ..policies import run_policy
from ..scenario import PAGE_SIZE
from .generator import SPLITS, Case, cases

VERSION = "v0.1"
# Published split fingerprints include the full ledger and the public interface.
PINS = {
    "train": "c01576d98f3745064b7900feb4fc8da924a755becbbf897b40b450f20d60a5da",
    "dev": "26d8ca92c9a65202f59c18c048110d2e23e3b985d5d49bb0272d7c7071c6bcce",
    "test": "73b102deca28665efcf6421529c6853f30e6b23e7af9ae9bd6d5cc80be58df8b",
    "ood": "538d7db56c263779574985c1bc498dbc8dc791a64c77e45f653a02cbb9c6fb12",
}


def encode(value: object) -> bytes:
    """Canonical UTF-8 encoding, with dataclasses represented by their fields."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=vars,
    ).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot(env: OrdersEnv) -> str:
    # Only the trusted driver sees the ledger, private labels and oracle answer.
    world = env._world
    return digest(
        encode([env.reset(), PAGE_SIZE, world, world.as_of("orders"), world.as_of("replica")])
    )


def open_case(record: dict) -> OrdersEnv:
    env = make(**record["options"])
    if _snapshot(env) != record["snapshot_sha256"]:
        raise ValueError(f"Snapshot mismatch for task {record['task_id']}")
    return env


def check_isolation(plans: dict[str, list[Case]]) -> None:
    """Only siblings in a single triplet may share a seed or group ID."""
    task_ids = set()
    owners = {}
    groups = {}
    for split, plan in plans.items():
        for case in plan:
            if case.task_id in task_ids:
                raise ValueError("Duplicate task ID")
            task_ids.add(case.task_id)
            seed = case.options["seed"]
            unit = (split, case.group_id or case.task_id)
            if seed <= 3999 or owners.setdefault(seed, unit) != unit:
                raise ValueError("Seed reused outside a triplet or reserved for the pilot")
            if (case.track == "paired") != bool(case.group_id):
                raise ValueError("Invalid grouping")
            if case.group_id and groups.setdefault(case.group_id, (split, seed)) != (split, seed):
                raise ValueError("Group crosses split or seed boundaries")


def _audit(plan: list[Case]) -> bytes:
    """Check prefixes and reference decisions before freezing any rows."""
    units = defaultdict(list)
    for case in plan:
        units[case.group_id or case.task_id].append(case)
    snapshots = {}
    for unit, members in units.items():
        # check_triplet expects clean, repairable, unavailable in that order.
        members.sort(key=lambda c: c.options["fault"])
        envs = tuple(make(**case.options) for case in members)
        if members[0].track == "paired":
            check_triplet(envs)
        elif not run_policy(envs[0], "verify")["info"]["success"]:
            raise ValueError(f"Reference cannot solve {unit}")
        for case, env in zip(members, envs, strict=True):
            if any("error" in frame["observation"] for frame in env.trace):
                raise ValueError(f"Reference attempted a blocked call in {unit}")
            snapshots[case.task_id] = _snapshot(env)
    # Preserve the shuffled task order. A policy never receives these records.
    return b"".join(
        encode({**vars(case), "snapshot_sha256": snapshots[case.task_id]}) + b"\n" for case in plan
    )


def _manifest(split: str, small: bool, plan: list[Case], data: bytes) -> dict:
    checksum = digest(data)
    if not small and checksum != PINS[split]:
        raise ValueError(f"Mismatch with published {VERSION} fingerprint for {split}")
    return {
        "version": VERSION,
        "split": split,
        "profile": "smoke" if small else "full",
        "n": len(plan),
        "tracks": dict(Counter(c.track for c in plan)),
        "groups": len({c.group_id for c in plan if c.group_id}),
        "sha256": checksum,
    }


def split_path(root: Path, split: str, small: bool) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    return root / VERSION / ("smoke" if small else "full") / split


def load_split(root: Path, split: str, *, small: bool = False) -> tuple[dict, list[dict]]:
    """Check the exact seeded design, bytes and release hash before a run."""
    path = split_path(root, split, small)
    plan = cases(split, small=small)
    data = (path / "cases.jsonl").read_bytes()
    manifest = _manifest(split, small, plan, data)
    if json.loads((path / "manifest.json").read_bytes()) != manifest:
        raise ValueError(f"Invalid manifest or checksum for {split}")
    records = [json.loads(line) for line in data.splitlines()]
    if len(records) != len(plan):
        raise ValueError(f"Wrong number of tasks for {split}")
    for case, row in zip(plan, records, strict=True):
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("snapshot_sha256"), str)
            or row != {**vars(case), "snapshot_sha256": row["snapshot_sha256"]}
        ):
            raise ValueError(f"Unexpected task configuration in {split}")
    return manifest, records


def prepare(root: Path, split: str, *, small: bool = False, validate: bool = False) -> dict:
    """Generate missing files atomically. Never replace an existing split."""
    plans = {s: cases(s, small=small) for s in SPLITS}
    check_isolation(plans)
    result = {}
    for name in SPLITS if split == "all" else (split,):
        path = split_path(root, name, small)
        plan = plans[name]
        if validate or path.exists():
            manifest, _ = load_split(root, name, small=small)
            if validate and digest(_audit(plan)) != manifest["sha256"]:
                raise ValueError(f"Reconstructed {name} snapshots differ from frozen data")
        else:
            data = _audit(plan)
            manifest = _manifest(name, small, plan, data)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                target = Path(temp) / name
                target.mkdir()
                (target / "cases.jsonl").write_bytes(data)
                (target / "manifest.json").write_bytes(encode(manifest) + b"\n")
                target.rename(path)
        result[name] = manifest
    return result
