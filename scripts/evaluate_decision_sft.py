"""Week 4D.3. Prepare and replay locally. Only smoke and collect use a GPU."""

import argparse
import json
import os
from pathlib import Path

from skepticrl.training import decision_collection, decision_replay


def main(argv=None):
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="NO")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("plan", help="Read only the public freeze")
    default = Path("artifacts/decision-evaluation")
    stages = {
        "prepare": "Verify both checkpoints and export label-free first decisions on CPU",
        "smoke": "Run six decisions and six episodes per arm on GPU without saving results",
        "collect": "Collect or resume both final adapters on one GPU",
        "check": "Replay sealed outputs on CPU and write the Dev comparison",
    }
    for name, help_text in stages.items():
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--training", type=Path, required=True, help="Parent of continuation/")
        cmd.add_argument(
            "--requests",
            type=Path,
            default=default / "requests.jsonl",
            help="Private JSONL written by prepare and read by other stages",
        )
        if name in ("collect", "check"):
            cmd.add_argument(
                "--out",
                type=Path,
                default=default / "results",
                help="Results directory shared by collect and check",
            )
        if name in ("prepare", "check"):
            cmd.add_argument("--full-dev", type=Path, required=True, help="Full 238 HF Dev archive")
            cmd.add_argument("--full-requests", type=Path, required=True, help="Full 238 JSONL")
            cmd.add_argument(
                "--full-results", type=Path, required=True, help="Full 238 score chunks"
            )
    args = parser.parse_args(argv)
    if args.mode == "plan":
        result = decision_collection.plan()
    elif args.mode in ("smoke", "collect"):
        return decision_collection.run(
            getattr(args, "out", None),
            args.requests,
            args.training / "continuation",
            smoke=args.mode == "smoke",
        )
    else:
        sources = decision_replay.Sources(
            args.training, args.full_dev, args.full_requests, args.full_results
        )
        if args.mode == "prepare":
            result = decision_replay.prepare(sources, args.requests)
            print("PREPARE OK ·", args.requests)
        else:
            result = decision_replay.check(sources, args.requests, args.out)
            print("CHECK OK ·", args.out / "report.md")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
