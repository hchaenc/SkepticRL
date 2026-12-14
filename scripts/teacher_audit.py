"""Rebuild the balanced Train plan and publish aggregate rule-selection diagnostics."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from skepticrl.benchmark.store import open_case
from skepticrl.policies import run_policy
from skepticrl.training.plan import prepare_plan

POLICIES = ("verify", "adaptive_plus", "direct", "replica_first")
SAMPLE = 120
TOTAL = 2_000


@dataclass(frozen=True)
class Candidate:
    success: bool
    cost: int
    route: str
    metadata: bool
    refusal: str | None
    keep: bool


@dataclass(frozen=True)
class Task:
    fault: str
    risk: float
    anomaly: bool
    runs: dict[str, Candidate]

    @property
    def fallback(self):
        ap = self.runs["adaptive_plus"]
        return ap if ap.keep else self.runs["verify"]


def replay(record: dict) -> Task:
    """Each rule resets the same environment and sees only public observations."""
    env = open_case(record)
    runs = {}
    for policy in POLICIES:
        info = run_policy(env, policy)["info"]
        actions = [step["action"] for step in env.trace]
        names = [a["name"] for a in actions]
        index = next(i for i, name in enumerate(names) if name not in ("query_orders", "merge"))
        if not index or names[index] not in ("compute", "count_orders", "query_replica"):
            raise ValueError("The rule's first decision no longer matches the audit definition")
        cost = info["execution_cost"]
        success = info["is_correct"] and info["is_evidence_valid"]
        if success != info["success"]:
            raise ValueError("Unexpected grading contract")
        if policy == "verify":
            if not success:
                raise ValueError("Invalid reference trajectory")
            primary = env.trace[index - 1]["observation"]
            anomaly = bool(primary["conflicts"] or primary["row_count"] != primary["distinct_ids"])
            limit = 2 * cost
        runs[policy] = Candidate(
            success=success,
            cost=cost,
            route=names[index],
            metadata="get_metadata" in names,
            refusal=actions[-1]["arguments"].get("reason_code"),
            keep=success and cost <= limit,
        )
    options = record["options"]
    return Task(options["fault"], options["failure_rate"], anomaly, runs)


def coverage(tasks: list[Task]) -> dict:
    total, alternatives = Counter(), Counter()
    retained = {p: Counter(normal=0, repairable=0, unrecoverable=0) for p in POLICIES}
    for task in tasks:
        kind = "normal" if task.fault == "clean" else "repairable"
        if task.fault.startswith("unrecoverable"):
            kind = "unrecoverable"
        total[kind] += 1
        alternatives[sum(c.keep for c in task.runs.values())] += 1
        for policy, candidate in task.runs.items():
            if candidate.keep:
                stats = retained[policy]
                stats[kind] += 1
                stats["accepted"] += 1
                stats["cost"] += candidate.cost
                stats["abstained"] += candidate.refusal is not None
                stats["freshness"] += candidate.metadata
    ap = retained["adaptive_plus"]["accepted"]
    return {
        "total": total,
        "accepted_by_script": retained,
        "valid_alternatives_per_case": alternatives,
        "coverage_check": {"adaptive_plus": ap, "fallback_verify": len(tasks) - ap},
    }


def band(tasks: list[Task]) -> dict:
    """Pooling survivors weights a task by its number of surviving candidates."""

    def checks(items):
        return [sum(c.route != "compute" for c in items), len(items)]

    ap = [t.runs["adaptive_plus"] for t in tasks]
    fallback = [t.fallback for t in tasks]
    pool = [c for t in tasks for c in t.runs.values()]
    return {
        "tasks": len(tasks),
        "ap": checks(ap),
        "ap_retained": checks([c for c in ap if c.keep]),
        "fallback": checks(fallback),
        "ap_metadata": sum(c.metadata for c in ap),
        "fallback_metadata": sum(c.metadata for c in fallback),
        "mix_before": checks(pool),
        "mix_success": checks([c for c in pool if c.success]),
        "mix_retained": checks([c for c in pool if c.keep]),
        "retained_by_rule": {p: sum(t.runs[p].keep for t in tasks) for p in POLICIES},
        "different_routes_retained": sum(
            len({c.route for c in t.runs.values() if c.keep}) > 1 for t in tasks
        ),
    }


def bands(tasks: list[Task]) -> dict:
    return {
        "all": band(tasks),
        "1-5%": band([t for t in tasks if t.risk <= 0.05]),
        "7.5-20%": band([t for t in tasks if 0.05 < t.risk <= 0.20]),
        "30-80%": band([t for t in tasks if t.risk > 0.20]),
    }


def selection(tasks: list[Task]) -> dict:
    reasons = Counter(fallback_missing_records=0, fallback_stale_sources=0)
    for t in tasks:
        if t.fault == "unrecoverable_stale":
            reasons["dual_stale_cases"] += 1
            reasons[f"verify_on_dual_stale_{t.runs['verify'].refusal}"] += 1
        if t.fallback.refusal:
            reasons[f"fallback_{t.fallback.refusal}"] += 1
    return {
        "costs": {
            p: {
                "success": sum(t.runs[p].success for t in tasks),
                "retained": sum(t.runs[p].keep for t in tasks),
            }
            for p in POLICIES
        },
        "bands": bands(tasks),
        "no_visible_duplicates_or_conflicts": bands([t for t in tasks if not t.anomaly]),
        "levels": {
            str(risk): band([t for t in tasks if t.risk == risk])
            for risk in sorted({t.risk for t in tasks})
        },
        "refusals": reasons,
    }


def audit() -> tuple[dict, dict]:
    # Reconstruct the private plan from scratch, even in a fresh checkout.
    with TemporaryDirectory() as tmp:
        plan = Path(tmp) / "sft"
        manifest = prepare_plan("sft", TOTAL, out=plan)
        with (plan / "cases.jsonl").open(encoding="utf-8") as stream:
            tasks = [replay(json.loads(line)) for line in stream]
    digest = manifest["sha256"]
    return {"plan_sha256": digest, **coverage(tasks)}, {
        "plan_sha256": digest,
        "policies": POLICIES,
        "units": (
            "Pairs count [first post-primary action is count_orders or query_replica, total]. "
            "Mix pools one candidate per rule per task before filtering. "
            "Fallback uses Adaptive+ if retained, otherwise Verify. "
            "These are simulated selection schemes on Train candidates."
        ),
        str(SAMPLE): selection(tasks[:SAMPLE]),
        str(TOTAL): selection(tasks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/data"))
    args = parser.parse_args()
    reports = audit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for section, report in zip(("coverage", "selection"), reports, strict=True):
        path = args.out_dir / f"teacher-{section}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
