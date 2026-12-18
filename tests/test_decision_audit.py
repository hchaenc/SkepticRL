"""Synthetic coverage for the aggregate-only Full 238 diagnostic."""

import json
from math import log

import pytest

from skepticrl.agents.compact_plan import RISK_LEVELS
from skepticrl.evaluation.continuous_risk import TOOLS
from skepticrl.training.decision_audit import checked_summary
from skepticrl.training.decision_stats import summarize

pytest.importorskip("numpy")


def _history(split, index, pages, low, *, edited=False, plateau=False):
    rows = []
    for i, risk in enumerate(RISK_LEVELS):
        # Raw four-name mass is 0.8. Conditional check probabilities are .25, .5, .75.
        compute = (0.6, 0.2 if plateau else 0.4, 0.2)[i]
        scores = dict(zip(TOOLS, map(log, [compute, 0.7 - compute, 0.05, 0.05])))
        rows.append(
            {
                "split": split,
                "task_id": f"private-{split}-{index}",
                "risk": risk,
                "natural": split != "dev" and i == int(edited),
                "paired": True,
                "pages": pages,
                "clean": True,
                "teacher": "compute" if not i else "count_orders",
                "outcome": low if not i else "count_orders",
                "scores": scores,
            }
        )
    return rows


def _rows():
    return (
        _history("train", 1, 1, "compute")
        + _history("train", 2, 2, "count_orders")
        + _history("train", 3, 1, "count_orders", edited=True)
        + _history("train", 4, 2, "count_orders", edited=True)
        + _history("validation", 1, 1, "compute")
        + _history("dev", 1, 1, "compute")
        + _history("dev", 2, 2, "invalid")
        + _history("dev", 3, 2, "compute", plateau=True)
    )


def test_raw_name_nll_monotonicity_and_privacy():
    rows = _rows()
    # An off-grid fault counts only towards original training outcomes.
    rows.append(
        dict(
            rows[0], task_id="private-fault", paired=False, risk=0.03, clean=False, outcome="other"
        )
    )
    result = checked_summary(rows)
    assert result["summary"] == summarize(rows)
    assert "private" not in json.dumps(result, allow_nan=False)
    audit = result["audit"]
    original = audit["original"]["train"]
    nll = -3 * log(0.6) - 2 * log(0.3)
    assert original["teacher_name_nll_total"] == pytest.approx(nll)
    assert original["teacher_name_nll"] == pytest.approx(nll / 5)
    assert original["low_1_to_5"]["n"] == 3
    assert original["one_percent_teacher_direct"]["n"] == 2
    assert original["one_percent_teacher_direct"]["mean_p_check"] == pytest.approx(0.25)
    assert audit["min_name_mass"] == pytest.approx(0.8)
    assert audit["grid"]["dev"] == {"histories": 3, "higher_at_80": 3, "strictly_monotone": 2}


def test_stratified_comparison_keeps_dev_weights_and_counts_each_history_once():
    rows = _rows()
    data = checked_summary(rows)["audit"]["standardized_1pct"]
    assert data == checked_summary(rows)["audit"]["standardized_1pct"]
    ref = data["train_original_clean"]
    assert ref["raw"]["checked"] == 1 and ref["raw"]["n"] == 2
    assert data["train_edited"]["raw"]["checked"] == 2
    assert data["train_grid"]["raw"]["n"] == 4
    # Dev has two two-page histories and one one-page history. Invalid earns no check.
    assert data["dev_grid"]["by_pages"]["2"]["invalid"] == 1
    assert data["dev_grid"]["dev_page_mix"]["greedy"] == 0
    assert ref["dev_page_mix"]["greedy"] == pytest.approx(2 / 3)
    interval = ref["posthoc_fixed_page_bootstrap_95pct"]["greedy"]
    assert interval == pytest.approx(dict.fromkeys(["dev_minus_train", "lower", "upper"], -2 / 3))
    pooled = data["train_grid"]["posthoc_fixed_page_bootstrap_95pct"]["greedy"]
    assert pooled["lower"] < pooled["dev_minus_train"] < pooled["upper"]


def test_reject_unrepresented_dev_strata_and_incomplete_measurements():
    rows = _rows() + _history("dev", 4, 3, "compute")
    with pytest.raises(ValueError, match="page stratum"):
        checked_summary(rows)
    with pytest.raises(ValueError, match="Incomplete"):
        checked_summary(_rows()[:-1])
    with pytest.raises(ValueError, match="fully scored"):
        checked_summary(
            [
                dict(r, scores=None, outcome=r["outcome"] if r["split"] == "dev" else None)
                for r in _rows()
            ]
        )
