"""Export aggregate, replay-checked Qwen3-4B Dev results for the public report."""

import argparse
import json
from pathlib import Path

from skepticrl.agents.compare import compare_runs
from skepticrl.agents.study import REVISION


def _subset(tasks, arm):
    """Count episodes with an attempted tool, even if it was blocked or repeated."""
    decisions = [task["arms"][arm] for task in tasks]
    return {
        "n": len(decisions),
        "successes": sum(d["success"] for d in decisions),
        "count_attempts": sum("count_orders" in d["actions"] for d in decisions),
        "metadata_attempts": sum("get_metadata" in d["actions"] for d in decisions),
        "replica_attempts": sum("query_replica" in d["actions"] for d in decisions),
    }


def _deployment(pilot):
    tasks = [t for t in pilot["tasks"] if t["track"] == "deployment"]
    groups = {
        "all": tasks,
        "clean": [t for t in tasks if t["fault"] == "clean"],
        "fault": [t for t in tasks if t["fault"] != "clean"],
        "high_risk": [t for t in tasks if t["risk"] >= 0.30],
    }
    return {
        arm: {name: _subset(rows, arm) for name, rows in groups.items()} for arm in pilot["arms"]
    }


def snapshot(root: Path) -> dict:
    # compare_runs enforces the complete arm, task and prompt matrix within each suite.
    suites = {suite: compare_runs(root, suite, "vllm") for suite in ("smoke", "pilot")}
    for data in suites.values():
        if data["backend"] != "vllm" or any(
            src["settings"]["revision"] != REVISION for src in data["sources"].values()
        ):
            raise ValueError("The published study requires the pinned Qwen3-4B vLLM runs")

    smoke, pilot = suites["smoke"], suites["pilot"]["prompts"]["standard"]
    # Only publish numeric comparisons and source fingerprints. Local paths,
    # endpoint configuration, task identifiers and action sequences stay local.
    return {
        "model": smoke["sources"]["Base"]["settings"]["model"],
        "revision": REVISION,
        "backend": "vllm",
        "bootstrap": {"resamples": smoke["resamples"], "seed": smoke["bootstrap_seed"]},
        "sources": {
            name: {
                arm: {k: src[k] for k in ("run_id", "config_sha256", "episodes_sha256")}
                for arm, src in data["sources"].items()
            }
            for name, data in suites.items()
        },
        "smoke": {prompt: group["arms"] for prompt, group in smoke["prompts"].items()},
        "pilot": pilot["arms"],
        "pilot_pairs": pilot["pairs"],
        "deployment": _deployment(pilot),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    parser.add_argument("--out", type=Path, default=Path("docs/data/qwen3-dev.json"))
    args = parser.parse_args()
    try:
        content = json.dumps(snapshot(args.root), indent=2, allow_nan=False) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content, encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
