"""Public coverage and matched costs for accepted mixed SFT demonstrations."""

from ..e0 import COST_GRID
from ..scenario import SLACK
from .coverage import BANDS, SKILLS, _coverage, _group
from .mix import STREAMS

_STRATA = {
    "stream": STREAMS,
    "count_price": COST_GRID,
    "budget_tier": SLACK,
    "visible": ("clear", "duplicate", "conflict"),
    "risk_band": BANDS,
    "primary_pages": (1, 2, 3, 4),
}
_PROOFS = {"missing_records", "stale_sources"}


def _cost(rows: list[dict]) -> dict:
    """Both totals cover the same complete episodes. Skills can overlap."""
    return {
        "n": len(rows),
        "execution_cost": sum(r["execution_cost"] for r in rows),
        "verify_cost": sum(r["verify_cost"] for r in rows),
    }


def _proof_counts(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "missing_records": sum("missing_records" in r["skills"] for r in rows),
        "stale_sources": sum("stale_sources" in r["skills"] for r in rows),
    }


def _grid(rows: list[dict]) -> dict:
    """A timestamp proof concerns two exhausted stale sources, without extra duplicate rows."""
    return {
        band: {
            str(pages): sum(r["risk_band"] == band and r["primary_pages"] == pages for r in rows)
            for pages in (1, 2, 3)
        }
        for band in BANDS
    }


def corpus_audit(rows: list[dict]) -> dict:
    """Count demonstrated skills after selection, including zero-opportunity strata."""
    kept = [r for r in rows if r["selected"]]
    missing_only, both = [], []
    for row in kept:
        opportunities = _PROOFS.intersection(row["eligible"])
        used = _PROOFS.intersection(row["skills"])
        if not used <= opportunities or len(used) != int(bool(opportunities)):
            raise ValueError("Expected exactly one eligible proof for each accepted refusal")
        if "stale_sources" in opportunities:
            both.append(row)
        elif "missing_records" in opportunities:
            missing_only.append(row)

    by = {}
    for field, levels in _STRATA.items():
        groups = _group(kept, field, levels)
        by[field] = {
            str(level): {**_cost(groups[level]), "skills": _coverage(groups[level])}
            for level in levels
        }
    return {
        "skills": _coverage(kept),
        "cost": _cost(kept),
        "cost_by_skill": {name: _cost([r for r in kept if name in r["skills"]]) for name in SKILLS},
        "refusal_proofs_by_opportunity": {
            "missing_only": _proof_counts(missing_only),
            "both": _proof_counts(both),
        },
        "stale_opportunities_by_band_and_pages": _grid(both),
        "stale_proofs_by_band_and_pages": _grid(
            [r for r in both if "stale_sources" in r["skills"]]
        ),
        "by": by,
    }
