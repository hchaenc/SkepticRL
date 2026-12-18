"""Week 4D checks run against public aggregates and synthetic decisions only."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from skepticrl.training import decision_plan as dp

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def _load(name):
    return json.loads((DATA / f"{name}.json").read_bytes())


def test_frozen_pair_and_aggregate_evidence():
    plan, audit = _load("decision-sft-plan"), _load("sft-decision-audit")
    dp.check_frozen(plan, audit)
    assert audit["plan"] == _load("sft-decision")["plan"]
    assert audit["mode"] == "check"
    assert sum(audit["plan"]["counts"].values()) == 5136
    cell = audit["summary"]["train"]["natural"]["by_risk"]["0.01"]["overall"]
    assert [cell[k] for k in ("n", "teacher_checked", "checked", "extra", "missed")] == [
        111,
        4,
        48,
        44,
        0,
    ]
    assert audit["audit"]["grid"]["dev"]["strictly_monotone"] == 326
    assert audit["audit"]["grid"]["dev"]["higher_at_80"] == 349
    assert plan["start"]["update"] == 238
    assert plan["loss"]["weights"] == {"continued_full": 1, "decision_weighted": 10}
    c, t = plan["coverage"], plan["training"]
    assert t["updates"] == t["schedule_steps"] == plan["evaluation"]["checkpoint"] == 48
    assert t["schedule_sha256"] == c["schedule_sha256"]
    assert t["learning_rate"] == 1e-5 and t["warmup_steps"] == 4
    assert (c["dialogues"], c["calls"], c["targets"], c["first_decisions"]) == (
        768,
        5110,
        268996,
        546,
    )
    assert c["denominator_all_updates"] == {
        arm: c["targets"] + (w - 1) * c["first_decisions"] for arm, w in dp.ARMS.items()
    }
    assert {k: x["n"] for k, x in c["one_percent_train"].items()} == {
        "revisited": 51,
        "not_revisited": 60,
    }
    for secret in ("task_id", "messages", "token_ids", "uuid", "scores", "indices"):
        assert f'"{secret}"' not in json.dumps([plan, audit])
    plan["training"]["warmup_steps"] += 1
    with pytest.raises(ValueError, match="changed"):
        dp.check_frozen(plan, audit)
    audit["full_rmse"] = 0
    with pytest.raises(ValueError, match="changed"):
        dp.check_frozen(_load("decision-sft-plan"), audit)


def test_only_original_first_discretionary_token_is_located(monkeypatch):
    def metadata(i, lesson, reasons):
        return (
            {
                "example_index": i,
                "teacher": "adaptive_plus",
                "lesson": lesson,
                "risk": 0.01,
                "reasons": reasons,
            },
            ["query_orders", "compute", "count_orders"],
            1,
        )

    entries = [
        metadata(0, "standard", ["read", "optional_route", "optional_route"]),
        metadata(1, "standard", ["read", "recovery", "optional_route"]),
        metadata(2, "verify", ["read", "requested_check", "optional_route"]),
    ]
    monkeypatch.setattr(dp, "_training_records", lambda plan: entries)
    mapping = {dp.risk_calls._OPEN: [9, 8], **{tool: [i] for i, tool in enumerate(dp.TOOLS)}}
    tokenizer = SimpleNamespace(encode=lambda s, add_special_tokens: mapping[s])
    turn = {"loss": {"full": 1}, "prompt_length": 1, "input_ids": [42, 9, 8, 0, 7]}
    plan = SimpleNamespace(read=lambda index: [None, turn, None])
    assert dp._positions(plan, tokenizer) == ({0: (1, 3)}, {0})
    turn["input_ids"][3] = 1
    with pytest.raises(ValueError, match="target"):
        dp._positions(plan, tokenizer)
    mapping["count_orders"] = [0, 1]
    with pytest.raises(ValueError, match="distinguish"):
        dp._positions(plan, tokenizer)


def _arm(gap):
    def count(n, total):
        return {"numerator": n, "denominator": total}

    return {
        "update": 48,
        "log_odds_gap": gap,
        "episodes": {
            "n": 200,
            "n_deployment": 120,
            "expected_utility": 0.8020411848643219,
            "counts": {
                "pdsr": count(17, 20),
                "abstention_recall": count(25, 28),
                "recovery_rate": count(14, 14),
            },
            "skills": {"counts": {"false_refusal_rate": count(0, 172)}},
            "format": {"counts": {"episode_format_error_rate": count(0, 200)}},
        },
        "risk": {
            "tasks": 349,
            "by_risk": [
                {
                    "failure_rate": risk,
                    "checked": n,
                    "counts": {"compute": 349 - n, "count_orders": n},
                }
                for risk, n in ((0.01, 104), (0.10, 200), (0.80, 332))
            ],
        },
    }


def test_no_new_test_row_on_tie_shared_shift_or_skill_decline():
    cohorts = _load("sft-compact-plan")["cohorts"]
    arms = {"continued_full": _arm(0.80), "decision_weighted": _arm(0.81)}
    base = ["base", "full", "selective", "paired_step_3", "adaptive_plus"]
    assert dp.review(cohorts, arms)["test_arms"] == [*base, "decision_weighted"]
    for a, b in ((0.80, 0.80), (0.9, 0.81), (0.7, dp.FULL_GAP)):
        trial = {"continued_full": _arm(a), "decision_weighted": _arm(b)}
        assert dp.review(cohorts, trial)["test_arms"] == base
    for key in ("recovery", "format", "utility", "low", "invalid"):
        trial = deepcopy(arms)
        weighted = trial["decision_weighted"]
        ep, low = weighted["episodes"], weighted["risk"]["by_risk"][0]
        if key == "recovery":
            ep["counts"]["recovery_rate"]["numerator"] -= 1
        elif key == "format":
            ep["format"]["counts"]["episode_format_error_rate"]["numerator"] = 1
        elif key == "utility":
            ep["expected_utility"] = 0.802
        elif key == "low":
            low.update(checked=105, counts={"compute": 244, "count_orders": 105})
        else:
            low["counts"].update(compute=244, invalid=1)
        assert dp.review(cohorts, trial)["test_arms"] == base
    for k, v in (("log_odds_gap", float("nan")), ("update", 47)):
        trial = deepcopy(arms)
        trial["continued_full"][k] = v
        with pytest.raises(ValueError, match="final update"):
            dp.review(cohorts, trial)
    del arms["continued_full"]
    with pytest.raises(ValueError, match="Both"):
        dp.review(cohorts, arms)
