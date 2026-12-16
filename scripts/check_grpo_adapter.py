"""Offline Full step-238 preflight in the prospective GRPO environment. No optimizer."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from skepticrl.training import grpo_preflight

# Retain the standalone script's imports for the existing local packaging check.
MODEL_PLAN = grpo_preflight.MODEL_PLAN
REFERENCE_SHA256 = grpo_preflight.REFERENCE_SHA256
_compare = grpo_preflight._compare
_measure = grpo_preflight._measure


def _reference(bundle, root):
    return grpo_preflight._reference(bundle, root, plan_sha256=MODEL_PLAN)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/3d3"))
    args = parser.parse_args(argv)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref = _reference(args.bundle, root)
        runtime, scores = _measure(ref, root)
    result = grpo_preflight._report(ref, runtime, scores)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
