"""Local SFT evidence audit. No model loading, serving, sampling or checkpoint selection."""

import json
import math
from pathlib import Path

from ..benchmark.store import digest, encode
from ..evaluation.weighted import weighted_protocol
from ..training.fit_audit import fit_audit
from ..training.probe_reference import validate_reference_plan
from ..training.route_audit import route_audit
from .sft_eval import _plan_json, evaluation_plan


def add_sft_audit_command(commands):
    parser = commands.add_parser(
        "sft-audit", help="Verify SFT fit, supervision and risk design offline"
    )
    parser.add_argument(
        "--section", choices=("all", "fit", "routes", "probes", "risk"), default="all"
    )
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/3d3/train"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/3d3/reference.json"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="Create a new aggregate JSON file")
    output.add_argument("--check", type=Path, help="Compare requested sections with an aggregate")


def _probe_audit(checkpoints, reference):
    """Two different fixtures. No normalization across a hand-picked list of tool names."""
    plan = _plan_json(*evaluation_plan(checkpoints=checkpoints))
    ref = validate_reference_plan(json.loads(reference.read_bytes()), plan)
    probes = {p["name"]: p["scores"] for p in ref["probes"]}
    rows = {}
    for fixture, risk in (("direct", "1%"), ("verify", "80%")):
        rows[risk] = {}
        for arm in plan:
            scores = {
                tool: math.exp(math.fsum(probes[f"{fixture}-{tool}"][arm]))
                for tool in ("compute", "count_orders", "query_replica")
            }
            scores["count_plus_replica"] = scores["count_orders"] + scores["query_replica"]
            rows[risk][arm] = scores
    return {
        "schema": "unpaired-tool-prefix-v1",
        "reference_sha256": ref["sha256"],
        "paired": False,
        "tool_prefix_mass": rows,
    }


def audit(args):
    rule = weighted_protocol()
    report = {
        "schema": "sft-audit-v1",
        "weighted_fallback": rule,
        "weighted_fallback_sha256": digest(encode(rule)),
    }
    if args.section in ("fit", "all"):
        report["fit"] = fit_audit(args.checkpoints)
    if args.section in ("routes", "all"):
        report["routes"] = route_audit()
    if args.section in ("probes", "all"):
        report["probes"] = _probe_audit(args.checkpoints, args.reference)
    if args.section in ("risk", "all"):
        from .risk_pairs import risk_plan

        report["risk"] = risk_plan(args.root)
    if args.section == "all":
        fit, routes = report["fit"], report["routes"]
        if fit["protocol_sha256"] != routes["protocol_sha256"] or any(
            epoch["turns"] != routes[f"{arm}_turns"]
            for arm, fit_arm in fit["arms"].items()
            for epoch in fit_arm["epochs"]
        ):
            raise ValueError("Training counts and supervision audit disagree")
    return report


def sft_audit_command(args):
    report = audit(args)
    if args.check:
        expected = json.loads(args.check.read_bytes())
        if not isinstance(expected, dict) or (
            args.section == "all" and expected.keys() != report.keys()
        ):
            raise ValueError("Unexpected SFT audit sections")
        for key, value in report.items():
            if key not in expected or encode(expected[key]) != encode(value):
                raise ValueError(f"SFT audit mismatch in {key}")
        print(f"SFT audit verified ({args.section})")
        return
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            f.write(data)
        print(f"Saved {args.out}")
    else:
        print(data, end="")
