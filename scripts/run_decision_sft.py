"""Audit Week 4D locally, exercise tiny CPU models, or continue one Full adapter on CUDA."""

import argparse
import json
import os
from pathlib import Path

from skepticrl.training import decision_data, decision_plan


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", default="audit", choices=("audit", "tiny", "train", "check")
    )
    parser.add_argument("--arm", choices=tuple(decision_plan.ARMS))
    parser.add_argument("--out", type=Path, default=Path("artifacts/training/v1/decision-sft"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "train" and not args.arm:
        parser.error("train requires an explicit --arm")
    if args.mode != "train" and (args.arm or args.resume):
        parser.error("--arm and --resume apply only to train")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.mode == "audit":
        frozen, data = decision_data.load()
        result = decision_data.audit(data, frozen)
    else:
        from skepticrl.training import decision_trainer as trainer

        if args.mode == "tiny":
            frozen, data = decision_data.public_plan(), trainer.tiny_data()
            for arm in decision_plan.ARMS:
                trainer.run(args.out, frozen, data, arm, tiny=True)
            result = trainer.check(args.out, frozen, data, tiny=True)
        else:
            frozen, data = decision_data.load()
            if args.mode == "train":
                result = trainer.run(args.out, frozen, data, args.arm, resume=args.resume)
            else:
                result = trainer.check(args.out, frozen, data)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
