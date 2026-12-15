"""Only matched aggregate readings belong in the Markdown and SVG outputs."""

from xml.etree import ElementTree

import pytest

from skepticrl.evaluation.risk_report import risk_markdown, risk_svg
from skepticrl.scenario import RISK_GRID


def _report(scope):
    design = {
        "profile": "smoke",
        "scope": scope,
        "backend": "mock",
        "protocol_sha256": "c" * 64,
        "task_id": "private_id",
    }
    scores = RISK_GRID if scope == "grid" else (RISK_GRID[0], RISK_GRID[-1])
    greedy = {
        "tasks": 4,
        "by_risk": [{"failure_rate": r, "checked": int(r >= 0.3)} for r in RISK_GRID],
        "high_only": 1,
        "low_only": 0,
        "high_minus_low": 0.25,
        "ci95": [0.0, 0.5],
    }
    continuous = {
        "tasks": 4,
        "by_risk": [{"failure_rate": r, "mean_log_odds": -1.1, "mean_mass": 0.86} for r in scores],
        "high_minus_low": 0.0,
        "ci95": [-0.1, 0.1],
    }
    arms = {
        arm: {"greedy": greedy, "continuous": continuous} for arm in ("selective", "base", "full")
    }
    return {"design": design, "arms": arms}


@pytest.mark.parametrize("scope,paths", [("grid", 6), ("endpoints", 3)])
def test_risk_curves_show_only_observed_values(scope, paths):
    report = _report(scope)
    md, svg = risk_markdown(report), risk_svg(report)
    for output in (md, svg):
        assert "MOCK" in output and "Smoke" in output and "Diagnostic only" in output
        assert "private_id" not in output
    assert "](risk.svg)" in md and "c" * 64 in md
    assert "+25.00 [+0.00, +50.00]" in md and "+0.0000 [-0.1000, +0.1000]" in md
    assert "| Base | 1.00% | 0/4 (0.00%) | -1.1000 | 86.000% |" in md
    root = ElementTree.fromstring(svg)
    assert len(root.findall(".//{*}polyline")) == paths
    assert len(root.findall(".//{*}circle/{*}title")) == (60 if scope == "grid" else 36)
    assert md.count("| — | — |") == (0 if scope == "grid" else 24)
    assert ("Endpoints only" in svg) == (scope == "endpoints")


def test_report_order_and_formal_labels():
    report = _report("grid")
    report["design"].update(profile="remaining", backend="vllm")
    for output in (risk_markdown(report), risk_svg(report)):
        assert "MOCK" not in output and "Remaining Dev" in output and "Smoke" not in output
        assert output.index("Base") < output.index("Full") < output.index("Selective")
