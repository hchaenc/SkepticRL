"""Checks for matched first-decision analysis using only synthetic IDs."""

import json
from math import log

import pytest

from skepticrl.agents.compact_plan import RISK_LEVELS
from skepticrl.evaluation.continuous_risk import TOOLS
from skepticrl.training.decision_stats import summarize


def _triplet(split, scored):
    rows = []
    for i, risk in enumerate(RISK_LEVELS):
        scores = dict(zip(TOOLS, map(log, [0.6 - 0.2 * i, 0.1 + 0.2 * i, 0.01, 0.09])))
        rows.append(
            {
                "split": split,
                "task_id": f"private-{split}",
                "risk": risk,
                "natural": split != "dev" and i == 0,
                "paired": True,
                "pages": 2,
                "clean": True,
                "teacher": TOOLS[i],
                "outcome": ("compute", "invalid", "count_orders")[i]
                if split == "dev" or scored
                else None,
                "scores": scores if scored else None,
            }
        )
    return rows


def test_archive_only_does_not_claim_sft_measurements():
    report = summarize(_triplet("train", False) + _triplet("dev", False))
    assert "private" not in json.dumps(report, allow_nan=False)
    train = report["train"]
    assert train["inputs"] == 3
    assert train["natural"]["overall"]["n"] == 1
    assert "checked" not in train["paired"]["overall"]
    dev = report["dev"]["paired"]
    assert dev["overall"]["checked"] == 1
    assert dev["overall"]["binary_match"] == 2
    assert dev["overall"]["exact_match"] == 1
    assert dev["overall"]["invalid"] == 1
    assert "mean_p_check" not in dev["overall"]
    assert dev["high_minus_low"]["outcome"]["high_only"] == 1


def test_condition_per_input_before_averaging_and_keep_off_grid_faults():
    rows = _triplet("validation", True)
    rows.append(
        dict(rows[0], task_id="fault", risk=0.2, paired=False, clean=False, outcome="get_metadata")
    )
    data = summarize(rows)["validation"]
    assert data["natural_clean"]["overall"]["n"] == 1
    assert data["natural"]["overall"]["extra"] == 1
    assert data["paired"]["overall"]["min_mass"] == pytest.approx(0.8)
    low = data["paired"]["by_risk"]["0.01"]["by_pages"]["2"]
    assert low["mean_p_check"] == pytest.approx(0.25)
    delta = data["paired"]["high_minus_low"]
    assert delta["p_check"] == pytest.approx(0.5)
    assert delta["log_odds"] == pytest.approx(2 * log(3))


@pytest.mark.parametrize(
    "error", ("missing", "duplicate", "pages", "clean", "scores", "mass", "nan", "outcome")
)
def test_reject_noncomparable_decisions(error):
    rows = _triplet("train", True)
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows.append(rows[1])
    elif error in ("mass", "nan"):
        rows[1]["scores"]["compute"] = 0.0 if error == "mass" else float("nan")
    else:
        rows[1][error] = {"pages": 1, "clean": False}.get(error)
    with pytest.raises(ValueError):
        summarize(rows)


def test_public_preparation_totals_and_matched_tools():
    from pathlib import Path

    from skepticrl.training import decision_gpu

    path = Path(__file__).resolve().parents[1] / "docs/data/sft-decision.json"
    data = json.loads(path.read_text())
    assert data["mode"] == "prepare"
    assert data["plan"]["requests_sha256"] == decision_gpu.REQUESTS
    assert data["plan"]["dev_overlap"] == {
        "episodes": 94,
        "same_prefix": 94,
        "grid_overlap": 23,
        "same_action": 23,
    }
    report = data["summary"]
    assert sum(s["inputs"] for s in report.values()) == decision_gpu.COUNT
    assert report["train"]["inputs"] + report["validation"]["inputs"] == decision_gpu.GENERATE
    for name, size, clean in (("train", 1291, 944), ("validation", 67, 50)):
        section = report[name]
        assert section["natural"]["overall"]["n"] == size
        assert section["natural_clean"]["overall"]["n"] == clean
        assert section["paired"]["overall"]["n"] == 3 * clean
        assert "checked" not in section["natural"]["overall"]
    dev = report["dev"]["paired"]["by_risk"]
    for risk, total, exact in (("0.01", 195, 154), ("0.1", 284, 274), ("0.8", 345, 140)):
        cell = dev[risk]["overall"]
        assert cell["checked"] == total and cell["exact_match"] == exact
        assert cell["binary_match"] + cell["extra"] + cell["missed"] == cell["n"] == 349
        assert total - cell["teacher_checked"] == cell["extra"] - cell["missed"]
        assert sum(c["checked"] for c in dev[risk]["by_pages"].values()) == total
    assert dev["0.8"]["overall"]["binary_match"] == 345
    assert dev["0.01"]["by_pages"]["3"]["checked"] == 126
