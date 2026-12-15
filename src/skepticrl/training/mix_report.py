"""Preview mixed Train scenarios or replay a prefix without exporting conversations."""

import json
from collections import Counter
from collections.abc import Iterable
from math import ceil

from ..benchmark import store
from ..scenario import PAGE_SIZE, Settings, sample_fault
from .coverage import BANDS, SKILLS, risk_band
from .dialogue import TEACHER
from .mix import STREAMS, TARGET, mix_case, quotas, screened_mix
from .supervision import OPTIONAL_ROUTE_WEIGHT


def _plan(targets: dict[str, int]) -> dict:
    first = {}
    summary = {}
    for name, n in targets.items():
        stream = STREAMS[name]
        first[name] = [mix_case(name, i) for i in range(n)]
        faults, pages, risks = Counter(), Counter(), Counter()
        stale = {band: {"1": 0, "2": 0, "3": 0} for band in BANDS}
        for case in first[name]:
            cfg = Settings(**case.options)
            fault = sample_fault(cfg) if cfg.fault == "sample" else cfg.fault
            band = risk_band(cfg.risk)
            count = str(ceil(cfg.visible / PAGE_SIZE))
            faults[fault] += 1
            pages[count] += 1
            risks[band] += 1
            if fault == "unrecoverable_stale":
                stale[band][count] += 1
        summary[name] = {
            "lesson": stream.lesson,
            "teacher": TEACHER[stream.lesson],
            "base_pages": pages,
            "risk_bands": risks,
            "faults": faults,
            "stale_pairs_by_band_and_base_pages": stale,
        }
    store.check_isolation(first)
    return {"initial_candidates": summary, "initial_sha256": store.digest(store.encode(first))}


def _routes(rows: list[dict]) -> dict:
    direct = sum(r["route"] == "compute" for r in rows)
    return {"n": len(rows), "direct": direct, "check": len(rows) - direct}


def summarize_mix(size: int, records: Iterable[tuple[dict, dict | None]]) -> dict:
    """Use the same statistics on in-memory probes and serialized training examples."""
    targets = quotas(size)
    attempts = []
    weight_sums = {
        key: Counter(full=0, selective=0, weighted=0)
        for key in ("all", "optional_direct", "optional_check")
    }
    for row, example in records:
        attempts.append(row)
        if not row["selected"]:
            continue
        if example is None:
            raise ValueError("Missing selected SFT example")
        assistant = [i for i, m in enumerate(example["messages"]) if m["role"] == "assistant"]
        for arm, weights in example["loss"].items():
            weight_sums["all"][arm] += sum(weights)
            # Only measure discretionary FIRST actions here, leaving later checks
            # and required conflict recovery out of the initiation comparison.
            if not row["route_supervised"]:
                kind = "optional_direct" if row["route"] == "compute" else "optional_check"
                first = row["reasons"].index("optional_route")
                weight_sums[kind][arm] += weights[assistant[first]]

    kept = [r for r in attempts if r["selected"]]
    if Counter(r["stream"] for r in kept) != targets:
        raise ValueError("Mixed SFT accepted counts differ from the planned quotas")
    if len({r["task_id"] for r in attempts}) != len(attempts):
        raise ValueError("Mixed SFT candidates reused a task")
    by_stream = {}
    for name in STREAMS:
        rows = [r for r in attempts if r["stream"] == name]
        selected = [r for r in rows if r["selected"]]
        by_stream[name] = {
            "attempted": _routes(rows),
            "correct": sum(r["is_correct"] for r in rows),
            "valid_evidence": sum(r["success"] for r in rows),
            "within_cost": sum(r["admissible"] for r in rows),
            "accepted": _routes(selected),
            "primary_pages": Counter(str(r["primary_pages"]) for r in selected),
            "by_risk": {
                band: {
                    "attempted": _routes([r for r in rows if r["risk_band"] == band]),
                    "accepted": _routes([r for r in selected if r["risk_band"] == band]),
                }
                for band in BANDS
            },
        }
    return {
        "attempted": _routes(attempts),
        "accepted": _routes(kept),
        "by_stream": by_stream,
        "outcomes": Counter(r["outcome"] for r in kept),
        "skills": {skill: sum(skill in r["skills"] for r in kept) for skill in SKILLS},
        "message_weight_sums": {
            key: {arm: round(value, 6) for arm, value in sums.items()}
            for key, sums in weight_sums.items()
        },
    }


def mix_report(target: int = TARGET, *, probe: int | None = None) -> dict:
    targets = quotas(target)
    if probe is not None:
        quotas(probe)
        if probe > target:
            raise ValueError("Probe cannot exceed the mixed SFT target")
    report = {
        "schema": "sft-mix-v1",
        "accepted_targets": targets,
        "optional_route_weights": {"full": 1, "selective": 0, "weighted": OPTIONAL_ROUTE_WEIGHT},
        **_plan(targets),
    }
    if probe is not None:
        examples = (
            (row, demo.example(include_weighted=True) if row["selected"] else None)
            for row, demo in screened_mix(probe)
        )
        report["probe"] = summarize_mix(probe, examples)
    return report


def add_mix_command(commands):
    p = commands.add_parser("sft-mix", help="Preview the mixed SFT plan on CPU, without exports")
    p.add_argument("--target", type=int, default=TARGET, help="Accepted target, multiple of 20")
    p.add_argument("--probe", type=int, help="Replay this many accepted examples in memory")


def mix_command(args):
    print(json.dumps(mix_report(args.target, probe=args.probe), indent=2, allow_nan=False))
