"""Verify the public ID Test results or extract them from a completed four-shard replay."""

import argparse
import gzip
import json
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path

from skepticrl.agents import final_parallel, final_plan
from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation import comparison, final_report
from skepticrl.evaluation.skills import _RECEIPTS

PUBLIC = Path("docs/data/id-test-results.json")
# The frozen evaluation output and the later descriptive breakdown have separate pins.
REPORT_SHA256 = "bf6a834b259db098d1550db3ad2d589cf8b151caab8262dd73c7ab3ff9fe8ad7"
POSTHOC_SHA256 = "fd749ec1e1c35fa0e27f47acd64fd1092fd51c99faf41d08c79093ed55edee93"
FULL, GRPO = "full", "paired_step_3"
TRANSITIONS = {
    (False, False): "both_failure",
    (False, True): "wins",
    (True, False): "losses",
    (True, True): "both_success",
}


def _read(path):
    return json.loads(path.read_bytes())


def _check_report(report):
    if digest(encode(report)) != REPORT_SHA256:
        raise ValueError("Expected the reviewed ID Test report")
    plan = final_plan.plan()
    if (
        report["plan_sha256"] != final_plan.PLAN_SHA256
        or report["dataset"] != plan["dataset"]
        or report["profile"] != "test"
        or report["backend"] != "hf"
        or set(report["arms"]) != set(plan["arms"])
        or report["bootstrap_seed"] != plan["analysis"]["seed"]
        or report["resamples"] != plan["analysis"]["resamples"]
    ):
        raise ValueError("Report does not match the frozen ID Test plan")


def _totals(pairs, denominator):
    """A slice contributes its *sum* of reward differences divided by the full sample size."""
    return {
        "n": len(pairs),
        "success_delta": sum(b["success"] - a["success"] for a, b in pairs),
        "cost_delta": sum(b["cost"] - a["cost"] for a, b in pairs),
        "utility_contribution": fsum(b["reward"] - a["reward"] for a, b in pairs) / denominator,
    }


def decompose(full, grpo):
    """Descriptive accounting after the locked comparison. No reweighting or model selection."""
    arms = comparison._aligned({FULL: full, GRPO: grpo})
    left, right = arms[FULL], arms[GRPO]
    strata = comparison._strata(full)
    tracks = {name: dict.fromkeys(TRANSITIONS.values(), 0) for name in strata}
    by_outcome, by_risk = defaultdict(list), defaultdict(list)
    gained_triplets = lost_triplets = new_evidence = 0
    for name, groups in strata.items():
        for group in groups:
            if name == "paired":
                before = all(left[k]["success"] for k in group)
                after = all(right[k]["success"] for k in group)
                gained_triplets += after and not before
                lost_triplets += before and not after
            for key in group:
                a, b = left[key], right[key]
                cell = TRANSITIONS[a["success"], b["success"]]
                tracks[name][cell] += 1
                if cell == "wins":
                    new_evidence += not any(a["behavior"][k] for k in _RECEIPTS) and any(
                        b["behavior"][k] for k in _RECEIPTS
                    )
                if name == "deployment":
                    label = "clean" if a["fault"] == "clean" else "fault_" + cell
                    band = "low" if a["risk"] <= 0.05 else "high" if a["risk"] >= 0.30 else "middle"
                    by_outcome[label].append((a, b))
                    by_risk[band].append((a, b))

    n = len(strata["deployment"])
    return {
        "by_track": tracks,
        "triplets_gained": gained_triplets,
        "triplets_lost": lost_triplets,
        "wins_with_new_evidence": new_evidence,
        "deployment_by_outcome": {k: _totals(v, n) for k, v in by_outcome.items()},
        "deployment_by_risk": {k: _totals(v, n) for k, v in by_risk.items()},
    }


def _contrast(report):
    return next(p for p in report["pairs"] if (p["left"], p["right"]) == (FULL, GRPO))


def _reconcile(report, posthoc):
    """Check both partitions separately. Summing across them would count every task twice."""
    tracks = posthoc["by_track"]
    contrast = _contrast(report)
    for name, size in report["dataset"]["tracks"].items():
        if sum(tracks[name].values()) != size:
            raise ValueError("Incorrect track size")
    for cell in TRANSITIONS.values():
        if sum(row[cell] for row in tracks.values()) != contrast[cell]:
            raise ValueError("Mismatch in paired successes")
    groups = report["dataset"]["groups"]
    if not isclose(
        (posthoc["triplets_gained"] - posthoc["triplets_lost"]) / groups, contrast["delta"]["pdsr"]
    ):
        raise ValueError("Mismatch in complete triplets")
    n = report["dataset"]["tracks"]["deployment"]
    cost = [report["arms"][m]["sampled_mean_cost"] for m in (FULL, GRPO)]
    deploy = tracks["deployment"]
    for partition in ("deployment_by_outcome", "deployment_by_risk"):
        rows = posthoc[partition].values()
        if (
            sum(row["n"] for row in rows) != n
            or sum(row["success_delta"] for row in rows) != deploy["wins"] - deploy["losses"]
            or not isclose(sum(row["cost_delta"] for row in rows) / n, cost[1] - cost[0])
            or not isclose(
                fsum(row["utility_contribution"] for row in rows),
                contrast["delta"]["expected_utility"],
                abs_tol=1e-12,
            )
        ):
            raise ValueError(f"Deployment totals disagree in {partition}")


def verify(summary):
    if (
        set(summary) != {"report", "posthoc"}
        or digest(encode(summary["posthoc"])) != POSTHOC_SHA256
    ):
        raise ValueError("Expected the reviewed post-hoc aggregate")
    _check_report(summary["report"])
    _reconcile(summary["report"], summary["posthoc"])


def load_public():
    summary = _read(PUBLIC)
    verify(summary)
    return summary


def _sealed_rows(folder, expected):
    """Bind archived episode data to the original seal, including the risk decision slots."""
    hashes, rows = [], []
    for path in sorted(folder.glob("*.json.gz")):
        slot = json.loads(gzip.decompress(path.read_bytes()))
        stored = slot.pop("sha256")
        if stored != digest(encode(slot)):
            raise ValueError("Modified result slot")
        hashes.append(stored)
        if slot["binding"][-1] is None:
            rows.append(slot["data"]["row"])
    if digest(encode(hashes)) != expected:
        raise ValueError("Result slots disagree with the shard seal")
    return rows


def extract(root):
    """Consume the merged, CPU-verified archive. Never copy private rows or device metadata."""
    report = _read(root / "report.json")
    _check_report(report)
    receipt = _read(root / "complete.json")
    if digest(encode(receipt)) != report["complete_sha256"]:
        raise ValueError("Unexpected merged receipt")
    rows = {FULL: [], GRPO: []}
    for i, expected in enumerate(receipt["shard_seals"]):
        folder = final_parallel.directory(root, i)
        seal = _read(folder / "complete.json")
        if digest(encode(seal)) != expected:
            raise ValueError("Unexpected shard seal")
        for arm, episodes in rows.items():
            episodes.extend(_sealed_rows(folder / arm, seal["digests"][arm]))
    summary = {"report": report, "posthoc": decompose(rows[FULL], rows[GRPO])}
    verify(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--archive", type=Path, help="Export from the merged private results directory"
    )
    mode.add_argument("--tables", action="store_true", help="Render the original ID Test report")
    args = parser.parse_args()
    if args.archive:
        summary = extract(args.archive)
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
        return
    summary = load_public()
    report = summary["report"]
    if args.tables:
        print(final_report.markdown(report), end="")
        return
    pair = _contrast(report)
    print(
        f"ID Test verified · {report['dataset']['n']:,} tasks · "
        f"{report['cohort']['risk_histories']} risk histories · "
        f"Paired GRPO − Full utility {final_report._change(pair, 'expected_utility')}"
    )


if __name__ == "__main__":
    main()
