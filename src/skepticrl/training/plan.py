"""Prepare private scenario inputs for a future teacher or rollout driver."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..benchmark import store
from ..benchmark.generator import Case
from ..scenario import Settings, sample_fault
from .sampling import plan_cases


def add_training_command(commands):
    p = commands.add_parser("training-plan", help="Preview or audit new training scenarios offline")
    p.add_argument("--mode", required=True, choices=("sft", "rl"))
    p.add_argument("--episodes", type=int, default=120, help="Number of candidate tasks")
    p.add_argument("--offset", type=int, default=0, help="First index within the chosen mode")
    p.add_argument(
        "--out", type=Path, help="Replay the reference policy and save a private plan directory"
    )


def _summary(cases: list[Case], mode: str, offset: int) -> dict:
    faults, groups, tiers, risks = Counter(), Counter(), Counter(), Counter()
    for case in cases:
        cfg = Settings(**case.options)
        fault = sample_fault(cfg) if cfg.fault == "sample" else cfg.fault
        group = "clean" if fault == "clean" else "recoverable"
        if fault in ("unrecoverable", "unrecoverable_stale"):
            group = "unrecoverable"
        faults[fault] += 1
        groups[group] += 1
        tiers[cfg.budget] += 1
        risks[str(cfg.risk)] += 1
    return {
        "schema": "training-plan-v1",
        "mode": mode,
        "offset": offset,
        "n": len(cases),
        "groups": dict(groups),
        "faults": dict(faults),
        "budget_tiers": dict(tiers),
        "published_risks": dict(risks),
    }


def prepare_plan(mode: str, n: int, *, offset: int = 0, out: Path | None = None) -> dict:
    """Avoid materializing ledgers during previews. Check every saved case before use."""
    cases = plan_cases(mode, n, offset=offset)
    summary = _summary(cases, mode, offset)
    if out is None:
        return summary

    # Share the benchmark's reference replay and snapshot format, without
    # writing into any benchmark split or changing its published fingerprints.
    store.check_isolation({mode: cases})
    data = store._audit(cases)
    summary.update(sha256=store.digest(data), reference_passed=len(cases))
    files = {"cases.jsonl": data, "manifest.json": store.encode(summary) + b"\n"}
    if out.exists():
        for name, contents in files.items():
            if not (out / name).is_file() or (out / name).read_bytes() != contents:
                raise ValueError(f"Existing plan differs at {out / name}. Choose a new --out")
        return summary
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        plan = Path(tmp) / "plan"
        plan.mkdir()
        for name, contents in files.items():
            (plan / name).write_bytes(contents)
        plan.rename(out)
    return summary


def training_command(args):
    result = prepare_plan(args.mode, args.episodes, offset=args.offset, out=args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
