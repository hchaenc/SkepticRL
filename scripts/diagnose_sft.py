"""First-decision diagnosis. Prepare and check locally. Smoke and collect on one GPU."""

import argparse
import json
import os
from pathlib import Path

from skepticrl.training import decision_gpu as gpu
from skepticrl.training.decision_audit import checked_summary
from skepticrl.training.decision_inputs import review
from skepticrl.training.decision_stats import summarize


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "smoke", "collect", "check"))
    parser.add_argument("--archive", type=Path, help="Original HF Dev-200 + risk archive")
    parser.add_argument(
        "--requests", type=Path, default=Path("artifacts/first-decision/requests.jsonl")
    )
    parser.add_argument("--results", type=Path, default=Path("artifacts/first-decision/results"))
    args = parser.parse_args()
    if args.mode in ("smoke", "collect"):
        gpu.run(args.requests, args.results, smoke=args.mode == "smoke")
        return
    if not args.archive:
        parser.error("prepare and check require --archive")
    ref, _ = gpu.reference(gpu.BUNDLE)
    result = {"schema": "sft-first-decision-v1", "mode": args.mode}
    if args.mode == "prepare":
        args.requests.parent.mkdir(parents=True, exist_ok=True)
        pending = args.requests.with_suffix(".partial")
        with pending.open("wb") as output:
            plan, rows = review(args.archive, export=output)
    else:
        records, gate, runtime = gpu.verify(args.results, gpu._inputs(args.requests), ref)
        plan, rows = review(args.archive, records=records)
        result.update(
            runtime={k: v for k, v in runtime.items() if k != "uuid"},
            full_rmse=gate["rmse"]["full"],
            max_abs=gate["max_absolute"],
        )
    if (
        plan["requests_sha256"] != gpu.REQUESTS
        or plan["labels_sha256"]
        != "6b4b56bc7ab1a252cb31846e991694cb8fd962287ba54f9facbb2e93478df2b1"
        or len(rows) != gpu.COUNT
    ):
        raise ValueError("Decision histories, membership or teacher labels changed")
    result["plan"] = plan
    if args.mode == "prepare":
        result["summary"] = summarize(rows)
        pending.replace(args.requests)
    else:
        result.update(checked_summary(rows))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
