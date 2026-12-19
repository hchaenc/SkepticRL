"""Verify the public Week 4D Dev results or extract them from the original CPU replay."""

import argparse
import json
from pathlib import Path

from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation import decision_behavior, decision_response
from skepticrl.training import decision_collection, decision_plan

DATA = Path("docs/data")
PUBLIC = DATA / "decision-sft-dev.json"
# Pin the reviewed aggregate independently of the private run and device metadata.
SUMMARY_SHA256 = "bddb95ac3f6aca2743bd759840df8b0a1c26c5951018368a4057d404f8ec79ec"


def verify(summary):
    if digest(encode(summary)) != SUMMARY_SHA256:
        raise ValueError("Expected the published Week 4D Dev aggregate")
    plan = summary["plan"]
    compact = json.loads((DATA / "sft-compact-plan.json").read_bytes())
    if plan != decision_collection.plan() or plan["compact_sha256"] != compact["sha256"]:
        raise ValueError("Mismatch with the frozen evaluation plan")

    risk = summary["response"]["risk"]
    arms = {
        arm: {
            "update": plan["checkpoint"],
            "risk": risk[arm],
            "episodes": summary["behavior"]["arms"][arm],
            "log_odds_gap": risk[arm]["log_odds_gap"],
        }
        for arm in plan["arms"]
    }
    verdict = decision_plan.review(compact["cohorts"], arms)
    if verdict != summary["admission"]:
        raise ValueError("Frozen admission rule disagrees with the published decision")
    return verdict


def extract(report):
    """Accept only the reviewed fields, including a check against unexpected nested data."""
    if report["full_probe"]["passed"] is not True:
        raise ValueError("Full 238 must pass the original preflight")
    summary = {k: report[k] for k in ("plan", "validation", "response", "behavior", "admission")}
    verify(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--report", type=Path, help="Export the aggregate from replay report.json")
    args.add_argument("--tables", action="store_true", help="Print Markdown from public data")
    options = parser.parse_args()
    if options.report:
        summary = extract(json.loads(options.report.read_bytes()))
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return

    summary = json.loads(PUBLIC.read_bytes())
    verdict = verify(summary)
    if options.tables:
        print(decision_response.render(summary["response"]))
        print(decision_behavior.render(summary["behavior"]))
        return
    status = "PASS" if "decision_weighted" in verdict["test_arms"] else "HOLD"
    print(f"Week 4D Dev verified · {status} · Test policies · " + ", ".join(verdict["test_arms"]))


if __name__ == "__main__":
    main()
