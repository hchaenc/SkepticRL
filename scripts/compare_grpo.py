"""Compare Full-238 and the first archived GRPO policy without any optimizer steps."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("plan", "run", "check"))
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/3d3"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if (args.mode == "plan") != (args.out is None):
        parser.error("Pass --out only for run and check")
    os.umask(0o077)
    os.environ.update(
        USE_HUB_KERNELS="NO",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    try:
        from skepticrl.training import grpo_compare as compare

        source = compare.source(args.pilot, args.smoke)
        if args.mode == "plan":
            print(json.dumps(compare.plan(source), indent=2))
            return 0
        if args.mode == "run":
            compare.run(source, args.bundle, args.pilot, args.out)
        report = compare.check(source, args.out)
        print(compare.render(report))
        print("CHECK OK · diagnostic only ·", args.out / "report.md")
    except (
        OSError,
        KeyError,
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
