"""Command-line demos with deterministic, auditable traces and zero network calls."""

import argparse
import json
from pathlib import Path

from .checks import smoke
from .env import make
from .policies import run_policy
from .scenario import FAULTS, OPS, SLACK


def demo(args):
    env = make(
        seed=args.seed,
        fault=args.fault,
        op=args.op,
        budget=args.budget,
        failure_rate=args.risk,
        count_cost=args.check_cost,
        visible=args.visible,
        missing=args.missing,
    )
    public = env.reset()
    print(public["question"])
    print(
        f"Fixture: {args.fault} | budget {public['budget']} | declared fault risk {args.risk:.1%}"
    )
    print(f"{'Policy':<10} {'Result':<23} {'Cost':>5} {'Reward':>9}  Submission")
    runs = {}
    for name in ("direct", "verify", "adaptive"):
        final = run_policy(env, name)
        info = final["info"]
        last = env.trace[-1]["action"]
        submission = last["arguments"]
        value = submission.get("value", submission.get("reason_code", "-"))
        print(
            f"{name:<10} {info['outcome']:<23} {info['execution_cost']:>5} "
            f"{final['reward']:>9.4f}  {value}"
        )
        runs[name] = env.trace
        if args.steps:
            for event in env.trace:
                tool = event["action"]["name"]
                obs = event["observation"]
                details = {
                    k: v
                    for k, v in obs.items()
                    if k not in ("rows_preview", "date_range", "status")
                }
                print(f"  {tool:<17} {details or event['action']['arguments']}")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(
            json.dumps({"task": public, "runs": runs}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved public observations and actions to {args.trace}")


def main():
    parser = argparse.ArgumentParser(prog="skepticrl", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Compare three public-information policies")
    example.add_argument("--seed", type=int, default=7)
    example.add_argument("--fault", choices=FAULTS, default="truncation")
    example.add_argument("--op", choices=OPS, default="sum")
    example.add_argument("--visible", type=int, default=100)
    example.add_argument("--missing", type=int, default=20)
    example.add_argument("--check-cost", type=int, default=2)
    example.add_argument("--risk", type=float, default=0.05)
    example.add_argument(
        "--budget", default="tight", help="tight, medium, wide, or a positive integer"
    )
    example.add_argument("--steps", action="store_true")
    example.add_argument("--trace", type=Path)
    check = commands.add_parser("check", help="Validate public prefixes and reference solutions")
    check.add_argument("--groups", type=int, default=10)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            if args.budget not in SLACK:
                args.budget = int(args.budget)
            demo(args)
        else:
            print(json.dumps(smoke(args.groups), indent=2))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
