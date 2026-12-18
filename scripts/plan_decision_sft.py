"""Check the public 4D plan or rebuild it offline from the original private SFT artifacts."""

import argparse
import json
from pathlib import Path

from skepticrl.training import decision_plan

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Recompute all coverage on CPU")
    args = parser.parse_args()
    audit = json.loads((DATA / "sft-decision-audit.json").read_bytes())
    if args.rebuild:
        plan = decision_plan.rebuild(audit)
    else:
        plan = json.loads((DATA / "decision-sft-plan.json").read_bytes())
    decision_plan.check_frozen(plan, audit)
    if args.rebuild:
        print(json.dumps(plan, indent=2, allow_nan=False))
    else:
        print("4D.0 OK · public audit and two-arm plan verified · no training")


if __name__ == "__main__":
    main()
