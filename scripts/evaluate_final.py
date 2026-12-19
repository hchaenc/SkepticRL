"""Week 5 ID evaluation. Only 'collect' can start a real Test run."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from skepticrl.agents import final_plan, final_study
from skepticrl.training.decision_gpu import BUNDLE


def main(argv=None):
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Verify the public lock without opening Test or loading models")
    for command, help_text in (
        ("verify", "Verify private files and tokenizer on CPU"),
        ("mock", "Run scripted policies on synthetic Dev smoke inputs"),
        ("smoke", "Run all four HF policies on synthetic Dev smoke inputs"),
        ("collect", "Run the full, locked ID Test study on one CUDA GPU"),
        ("status", "Count private result files without reading scores"),
        ("check", "Replay a sealed run on CPU and recompute the report"),
    ):
        action = sub.add_parser(command, help=help_text)
        if command in ("verify", "smoke", "collect"):
            action.add_argument("--bundle", type=Path, default=BUNDLE)
            action.add_argument(
                "--paired", type=Path, required=True, help="Paired step-3 adapter directory"
            )
        if command != "verify":
            action.add_argument("--out", type=Path, required=True)
        if command in ("collect", "check"):
            action.add_argument("--root", type=Path, default=final_study.ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            print(json.dumps(final_plan.plan(), indent=2, sort_keys=True))
            print(f"PLAN OK · {final_plan.PLAN_SHA256}", file=sys.stderr)
        elif args.command == "status":
            final_study.status(args.out)
        elif args.command == "verify":
            final_study.verify(args.bundle, args.paired)
            print("FILES OK · three adapters, Full reference and tokenizer · no inference")
        else:
            result = final_study.run(**vars(args))
            if args.command == "collect":
                print(f"SEALED · {result['complete_sha256']} · run check on CPU")
            else:
                print(
                    f"{args.command.upper()} OK · {result['profile']} · {result['backend']} · {args.out / 'report.md'}"
                )
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        EOFError,
        OSError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
