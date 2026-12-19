"""CPU-only integration tests. No private data or model weights."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation import decision_report as report
from skepticrl.training import decision_inputs, decision_plan
from skepticrl.training import decision_replay as dr


def test_revisit_indices_must_match_even_with_equal_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "DEFAULT_OUT", tmp_path)
    rows = [{"task_id": x, "split": "train", "risk": 0.01} for x in ("a", "b")]
    (tmp_path / "split.json").write_bytes(encode({"records": rows}))
    data = SimpleNamespace(positions={0: (), 1: ()}, groups=[{"indices": [0]}])
    counts = {
        name: {"n": 1, "indices_sha256": digest(encode([i]))}
        for i, name in enumerate(("revisited", "not_revisited"))
    }
    frozen = {"coverage": {"one_percent_train": counts}}
    assert dr._revisited(data, rows, frozen) == {"a"}
    data.groups[0]["indices"] = [1]
    with pytest.raises(ValueError, match="membership"):
        dr._revisited(data, rows, frozen)


def test_dev_reexecutes_candidate_tokens_without_parent_or_teacher_labels(monkeypatch):
    points = [
        (
            {"split": split, "natural": natural, "teacher": "count_orders"},
            SimpleNamespace(messages=[i], tools=[]),
            None,
            "count_orders" if split == "dev" else None,
        )
        for i, (split, natural) in enumerate([("train", True), ("train", False), ("dev", False)])
    ]
    original = [
        {
            "tokens": None if outcome else [1],
            "scores": {},
            "request_sha256": digest(decision_inputs._wire(prompt, outcome is None)),
        }
        for _, prompt, _, outcome in points
    ]
    monkeypatch.setattr(dr, "_original", lambda sources: original)
    monkeypatch.setattr(decision_inputs, "_points", lambda *a: iter(points))
    monkeypatch.setattr(decision_inputs, "load_tokenizer", lambda path: None)
    monkeypatch.setattr(
        decision_inputs,
        "_receipt",
        lambda tokens, *_: {1: "count_orders", 2: "compute", 3: "invalid"}[tokens[0]],
    )
    src = SimpleNamespace(full_dev=None)
    expected, _ = decision_inputs.review(None, records=original)
    monkeypatch.setattr(dr, "summarize", lambda full: {})
    monkeypatch.setattr(
        dr.decision_data, "_audit_record", lambda: {"plan": expected, "summary": {}}
    )
    wires = [decision_inputs._wire(points[i][1], True) for i in (0, 2)]
    monkeypatch.setattr(dr.collection, "REQUESTS", digest(b"".join(wires)))
    monkeypatch.setattr(dr.collection, "N", 2)
    candidates = {
        arm: [{"request_sha256": digest(w), "tokens": [i], "scores": {}} for w in wires]
        for i, arm in enumerate(decision_plan.ARMS, start=2)
    }
    raw, rows = dr._decisions(src, candidates)
    assert raw == b"".join(wires)
    assert all(set(json.loads(w)) == {"messages", "tools", "generate"} for w in wires)
    assert rows["full"][-1]["outcome"] == "count_orders"
    assert rows["continued_full"][-1]["outcome"] == "compute"
    assert rows["decision_weighted"][-1]["outcome"] == "invalid"
    candidates["decision_weighted"].reverse()
    with pytest.raises(ValueError, match="prefix"):
        dr._decisions(src, candidates)
    del candidates["continued_full"]
    with pytest.raises(ValueError, match="both continuations"):
        dr._decisions(src, candidates)


def test_verified_report_only_admits_strict_gain_and_all_guards(monkeypatch, tmp_path):
    def rate(n, d):
        return {"numerator": n, "denominator": d}

    def point(level, n):
        return {
            "failure_rate": level,
            "counts": {"compute": 349 - n, "count_orders": n},
            "checked": n,
        }

    parent = {
        "n": 200,
        "n_deployment": 120,
        "expected_utility": report.FULL["utility"],
        "counts": {
            "pdsr": rate(17, 20),
            "abstention_recall": rate(25, 28),
            "recovery_rate": rate(14, 14),
        },
        "skills": {"counts": {"false_refusal_rate": rate(0, 172)}},
        "format": {"counts": {"episode_format_error_rate": rate(0, 200)}},
    }
    episodes = {a: deepcopy(parent) for a in ("full", *decision_plan.ARMS)}
    risk = {
        a: {
            "log_odds_gap": gap,
            "tasks": 349,
            "by_risk": [point(0.01, 104), point(0.10, 180), point(0.80, 332)],
        }
        for a, gap in zip(episodes, [decision_plan.FULL_GAP, 0.82, 0.83], strict=True)
    }
    monkeypatch.setattr(report.decision_response, "analyze", lambda *a: {"risk": risk})
    monkeypatch.setattr(report.decision_behavior, "summarize", lambda e: {"arms": e})
    monkeypatch.setattr(report.decision_response, "render", lambda r: "risk")
    monkeypatch.setattr(report.decision_behavior, "render", lambda r: "behavior")
    validation = dict.fromkeys(("val_loss_all", "val_loss_required", "val_loss_optional"), 0.01)
    result = dr.Replay(b"", {}, set(), parent, dict.fromkeys(decision_plan.ARMS, validation))
    monkeypatch.setattr(dr, "replay", lambda *a, **kw: result)
    monkeypatch.setattr(dr.decision_session, "handoff", lambda root: {})
    spec = json.loads((dr.decision_data._DATA / "sft-compact-plan.json").read_bytes())
    runtime = {"gpu": "example", "uuid": "GPU-private"}
    gate = {"probe_count": 16, "positions": 33, "rmse": {"full": 0.1}, "max_absolute": 0.4}

    def verify(*args):
        return spec, ({}, {a: episodes[a] for a in decision_plan.ARMS}, "abc", runtime, gate)

    monkeypatch.setattr(dr.collection, "verify", verify)
    args = SimpleNamespace(training=tmp_path), None, tmp_path

    verdict = dr.check(*args)
    assert verdict["test_arms"] == [*decision_plan.ORIGINAL_TEST, "decision_weighted"]
    assert "Add Decision-weighted" in (tmp_path / "report.md").read_text()
    assert "GPU-private" not in (tmp_path / "report.json").read_text()
    risk["decision_weighted"]["log_odds_gap"] = 0.82
    assert dr.check(*args)["test_arms"] == list(decision_plan.ORIGINAL_TEST)
    assert "Keep the original five" in (tmp_path / "report.md").read_text()
    risk["decision_weighted"]["log_odds_gap"] = 0.83
    episodes["decision_weighted"]["counts"]["recovery_rate"] = rate(13, 14)
    verdict = dr.check(*args)
    assert verdict["mechanism_pass"] and verdict["test_arms"] == list(decision_plan.ORIGINAL_TEST)
    risk["full"]["log_odds_gap"] += 1e-12
    with pytest.raises(ValueError, match="frozen Dev reference"):
        dr.check(*args)
