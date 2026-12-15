"""Exercise the public audit on mixed teacher replays with both kinds of refusal."""

import json

import pytest

from skepticrl.training.corpus_audit import corpus_audit
from skepticrl.training.coverage import BANDS, _coverage
from skepticrl.training.mix import screened_mix


@pytest.fixture(scope="module")
def attempts():
    return [row for row, _ in screened_mix(40)]


def test_audit_counts_selected_paths_and_matched_spend_only(attempts):
    kept = [r for r in attempts if r["selected"]]
    result = corpus_audit(attempts)
    assert len(kept) == 40 < len(attempts)
    assert result == corpus_audit(kept) and result["skills"] == _coverage(kept)
    for metric in ("n", "execution_cost", "verify_cost"):
        total = len(kept) if metric == "n" else sum(r[metric] for r in kept)
        assert result["cost"][metric] == total
        for groups in result["by"].values():
            assert sum(group[metric] for group in groups.values()) == total
    for name, skill in result["skills"].items():
        assert result["cost_by_skill"][name]["n"] == skill["passed"]
        for groups in result["by"].values():
            for column in ("eligible", "attempted", "passed", "full_turns", "selective_turns"):
                assert (
                    sum(group["skills"][name][column] for group in groups.values()) == skill[column]
                )
    raw = json.dumps(result, allow_nan=False)
    assert all(r["task_id"] not in raw and r["snapshot_sha256"] not in raw for r in attempts)


def test_stale_opportunities_cover_either_proof_and_retain_empty_cells(attempts):
    result = corpus_audit(attempts)
    dual = result["refusal_proofs_by_opportunity"]["both"]
    assert dual["n"] == dual["missing_records"] + dual["stale_sources"]
    assert dual["missing_records"] > 0 and dual["stale_sources"] > 0
    assert dual["n"] == result["skills"]["stale_sources"]["eligible"]
    opportunities = result["stale_opportunities_by_band_and_pages"]
    proofs = result["stale_proofs_by_band_and_pages"]
    assert set(proofs) == set(opportunities) == set(BANDS)
    assert sum(sum(b.values()) for b in proofs.values()) == dual["stale_sources"]
    for band in BANDS:
        assert set(proofs[band]) == {"1", "2", "3"}
        for page, n in proofs[band].items():
            assert n <= opportunities[band][page]
    small = corpus_audit(attempts[:20])
    assert small["skills"]["stale_sources"]["status"] == "missing"
    assert (
        small["by"]["primary_pages"]["4"]["skills"]["stale_sources"]["status"] == "no_opportunity"
    )


def test_refusal_must_demonstrate_one_applicable_proof(attempts):
    row = next(r for r in attempts if "stale_sources" in r["skills"])
    with pytest.raises(ValueError, match="eligible proof"):
        corpus_audit([{**row, "skills": {}}])
    with pytest.raises(ValueError, match="eligible proof"):
        corpus_audit([{**row, "skills": {**row["skills"], "missing_records": [0]}}])
