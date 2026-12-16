"""Plan, run on a single GPU, or verify a private Train-only GRPO rehearsal."""

import argparse
import json
import os
from pathlib import Path

from skepticrl.training import grpo_pilot as pilot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("plan", "smoke", "pilot", "check"))
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/3d3"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "plan":
        if args.out or args.smoke:
            parser.error("Planning has no outputs or prerequisites")
        print(json.dumps({m: pilot.plan(m) for m in pilot.STAGES}, indent=2))
        return 0
    if not args.out:
        parser.error("Pass --out")
    if args.mode == "pilot" and not args.smoke:
        parser.error("Pass --smoke for the verified two-update run")
    if args.mode == "smoke" and args.smoke:
        parser.error("Smoke always starts from Full")
    try:
        if args.mode == "check":
            report = pilot.check(args.out, smoke=args.smoke)
            print(pilot.render(report))
        else:
            os.umask(0o077)
            os.environ.update(
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
            )
            from skepticrl.training.grpo_gpu import run

            report = run(args.mode, args.bundle, args.out, args.smoke)
        print(f"CHECK OK · {report['mode']} · {args.out / 'report.md'}")
        if report["mode"] == "smoke" and not pilot.smoke_ready(report):
            print("PILOT BLOCKED · inspect the two optimizer windows")
        if report["mode"] == "pilot":
            print(pilot.decision_line(report))
        return 0
    except (OSError, ImportError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
