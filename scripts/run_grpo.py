"""Plan, run on a single GPU, or verify a private Train-only GRPO rehearsal."""

import argparse
import json
import os
from pathlib import Path

from skepticrl.training import grpo_pilot as pilot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "plan",
            "short-plan",
            "short-compare",
            "short-audit",
            "paired-plan",
            "paired-cpu",
            "paired-audit",
            "paired",
            "smoke",
            "pilot",
            "short",
            "check",
            "audit",
        ),
    )
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/3d3"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--arm", choices=("a", "b"))
    parser.add_argument("--runs", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"))
    args = parser.parse_args(argv)
    two_runs = args.mode in ("short-compare", "short-audit")
    if two_runs != (args.runs is not None):
        parser.error("Use --runs RUN_A RUN_B with short-compare or short-audit only")
    if (args.mode == "short") != (args.arm is not None):
        parser.error("Pass --arm a or --arm b only for --mode short")
    if args.mode in ("plan", "short-plan", "paired-plan", "paired-cpu"):
        if args.out or args.smoke:
            parser.error("Planning has no outputs or prerequisites")
        if args.mode == "paired-cpu":
            from skepticrl.training.grpo_paired_cpu import compare

            print(json.dumps(compare(), indent=2, allow_nan=False))
            return 0
        if args.mode == "paired-plan":
            from skepticrl.training.grpo_paired_plan import plan

            print(json.dumps(plan(), indent=2, allow_nan=False))
            return 0
        plans = (
            {arm: pilot.plan("short", arm=arm) for arm in ("a", "b")}
            if args.mode == "short-plan"
            else {m: pilot.plan(m) for m in pilot.STAGES}
        )
        print(json.dumps(plans, indent=2))
        return 0
    if two_runs and args.out:
        parser.error("Short comparison writes to stdout")
    if not args.runs and not args.out:
        parser.error("Pass --out")
    if (
        two_runs or args.mode in ("pilot", "short", "paired", "audit", "paired-audit")
    ) and not args.smoke:
        parser.error("Pass --smoke for the verified two-update run")
    if args.mode == "smoke" and args.smoke:
        parser.error("Smoke always starts from Full")
    try:
        if args.mode == "short-audit":
            from skepticrl.training.grpo_short_audit import audit

            result = audit(*args.runs, smoke=args.smoke)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        if args.mode == "short-compare":
            from skepticrl.training.grpo_short import compare

            a, b = (pilot.check(path, smoke=args.smoke) for path in args.runs)
            print(compare(a, b))
            return 0
        if args.mode in ("audit", "paired-audit"):
            if args.mode == "paired-audit":
                from skepticrl.training.grpo_paired_audit import audit
            else:
                from skepticrl.training.grpo_audit import audit

            print(
                json.dumps(audit(args.out, args.smoke), indent=2, sort_keys=True, allow_nan=False)
            )
            return 0
        if args.mode == "check":
            report = pilot.check(args.out, smoke=args.smoke)
            print(pilot.render(report))
        else:
            os.umask(0o077)
            os.environ.update(
                USE_HUB_KERNELS="NO",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            )
            from skepticrl.training.grpo_gpu import run

            report = run(args.mode, args.bundle, args.out, args.smoke, arm=args.arm)
        print(f"CHECK OK · {report['mode']} · {args.out / 'report.md'}")
        if report["mode"] == "smoke" and not pilot.smoke_ready(report):
            print("PILOT BLOCKED · inspect the two optimizer windows")
        if report["mode"] in ("pilot", "short", "paired"):
            print(pilot.decision_line(report))
        return 0
    except (OSError, ImportError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
