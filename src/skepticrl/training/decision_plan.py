"""Freeze the Week 4D continuation comparison. No optimizer, model or Test examples."""

import json
from collections import Counter
from math import isfinite
from statistics import median

from ..agents import compact_plan, risk_calls
from ..benchmark.store import digest, encode
from ..evaluation.continuous_risk import TOOLS
from ..evaluation.grpo_targets import _numerator, dev_targets, evaluation_plan
from ..models.hf_behavior import STACK
from . import decision_gpu, sft
from .alignment import DIALOGUES_PER_UPDATE
from .freeze import DEFAULT_OUT, TOKENS
from .qwen_tokens import TOKENIZER_DIR, load_tokenizer
from .route_audit import _training_records

UPDATES = 48
ARMS = {"continued_full": 1, "decision_weighted": 10}
FULL_GAP = 0.7705459872986384
RECOVERY = 14
FORMAT_ERRORS = 0
ORIGINAL_TEST = ("base", "full", "selective", "paired_step_3", "adaptive_plus")
PLAN_SHA256 = "57ee7d178b50097c7312aa5033cce13709a71edfc4eff4a7825948c6b6a5e566"


def _positions(plan, tokenizer):
    """Locate one unshifted target per discretionary Standard opening in all of Train."""
    opening = tokenizer.encode(risk_calls._OPEN, add_special_tokens=False)
    names = {name: tokenizer.encode(name, add_special_tokens=False) for name in TOOLS}
    if len({ids[0] for ids in names.values()}) != len(TOOLS):
        raise ValueError("First tool-name token does not distinguish all four routes")
    positions, low = {}, set()
    for row, tools, first in _training_records(plan):
        if row["lesson"] != "standard" or row["reasons"][first] != "optional_route":
            continue
        index = row["example_index"]
        turn = plan.read(index)[first]
        start = turn["prompt_length"]
        end = start + len(opening)
        name = names[tools[first]]
        if (
            row["teacher"] != "adaptive_plus"
            or turn["loss"]["full"] != 1
            or turn["input_ids"][start : end + len(name)] != opening + name
            or index in positions
        ):
            raise ValueError("Unexpected decision target")
        positions[index] = (first, end)
        if row["risk"] == 0.01:
            low.add(index)
    return positions, low


def _coverage(plan, groups, positions, low):
    counts = Counter()
    targets, shares = [], []
    used = set()
    for group in groups:
        n = m = 0
        for index in group["indices"]:
            if index in used or index in plan.validation:
                raise ValueError("Repeated or held-out continuation example")
            used.add(index)
            for turn in plan.read(index):
                n += len(turn["input_ids"]) - turn["prompt_length"]
                counts["calls"] += 1
                counts["forward_tokens"] += len(turn["input_ids"])
            if index in positions:
                targets.append([index, *positions[index]])
                m += 1
        counts["targets"] += n
        weight = ARMS["decision_weighted"]
        shares.append(weight * m / (n + (weight - 1) * m))
    if (len(positions), len(low), len(used), len(targets), len(used & low)) != (
        1291,
        111,
        768,
        546,
        51,
    ):
        raise ValueError("Unexpected decision coverage")
    return {
        **counts,
        "dialogues": len(used),
        "schedule_sha256": digest(encode(groups)),
        "decision_positions_sha256": digest(encode(targets)),
        "first_decisions": len(targets),
        "one_percent_train": {
            name: {"n": len(indices), "indices_sha256": digest(encode(sorted(indices)))}
            for name, indices in (("revisited", used & low), ("not_revisited", low - used))
        },
        "denominator_all_updates": {
            arm: counts["targets"] + (w - 1) * len(targets) for arm, w in ARMS.items()
        },
        "weighted_decision_share_per_update": {
            "min": min(shares),
            "median": median(shares),
            "max": max(shares),
        },
    }


def protocol(audit, full, training, coverage):
    """Publish only aggregate evidence, immutable input fingerprints and arm-independent settings."""
    if audit["summary"]["dev"]["paired"]["high_minus_low"]["log_odds"] != FULL_GAP:
        raise ValueError("Unexpected Full Dev log-odds contrast")
    dev = evaluation_plan()
    # The earlier GRPO ranking rule does not select among continuation updates.
    del dev["selection_order"]
    return {
        "schema": "decision-weighted-sft-v1",
        "diagnostic_sha256": digest(encode(audit)),
        "start": {k: full[k] for k in ("update", "weights_sha256", "adapter_config_sha256")},
        "training": training,
        "stack": STACK,
        "coverage": coverage,
        "loss": {
            "target": "standard_first_optional_route_first_tool_name_token",
            "weights": ARMS,
            "other_full_targets": 1,
            "masked": 0,
            "normalization": "sum_weighted_nll_over_sum_weights_per_update",
        },
        "selection": {
            "validation": "report_only",
            "weight_sweep": False,
            "early_stopping": False,
            "restart_after_negative_result": False,
        },
        "evaluation": {
            **dev,
            "checkpoint": UPDATES,
            "backend": "hf",
            "decode": "standard_ab_greedy_no_thinking",
            "continuous": "temperature_one_four_complete_names_given_tool_call_opening",
            "risk_prompts_sha256": compact_plan.RISK_PROMPTS_SHA256,
            "full_log_odds_gap": FULL_GAP,
            "mechanism": "mean_log_odds_gap_strictly_above_full_and_continued_full",
            "paired_bootstrap": {"unit": "history", "draws": 1000, "seed": 42, "ci": 0.95},
            "extra_guards": {
                "observable_recovery": [RECOVERY, 14],
                "episode_format_errors": [FORMAT_ERRORS, 200],
            },
            "test_gate": "all_dev_goals_and_guards_and_extra_guards_and_mechanism",
            "test_always": list(ORIGINAL_TEST),
            "test_if_pass": "decision_weighted",
        },
    }


def rebuild(audit):
    return prepare(audit)[0]


def prepare(audit):
    """Rebuild and expose the exact verified inputs for the continuation trainer."""
    plan = sft.load_plan(DEFAULT_OUT, TOKENS, "train")
    groups = plan.groups[:UPDATES]
    if any(g["epoch"] != 1 or len(g["indices"]) != DIALOGUES_PER_UPDATE for g in groups):
        raise ValueError("Expected complete first-epoch updates")
    decision_gpu.reference(decision_gpu.BUNDLE)
    full = json.loads((decision_gpu.BUNDLE / "plan.json").read_bytes())["full"]
    positions, low = _positions(plan, load_tokenizer(TOKENIZER_DIR))
    coverage = _coverage(plan, groups, positions, low)
    training = sft.settings(plan, "train", 1)
    training.update(
        schema="decision-continuation-v1",
        mode="continuation",
        schedule_sha256=coverage["schedule_sha256"],
        source_epoch=1,
        dialogues_per_update=DIALOGUES_PER_UPDATE,
        updates=UPDATES,
        schedule_steps=UPDATES,
        optimizer_state="fresh",
        betas=[0.9, 0.999],
        eps=1e-8,
        learning_rate=1e-5,
        warmup_steps=4,
        scheduler="linear_warmup_cosine_decay",
    )
    return protocol(audit, full, training, coverage), plan, positions


def check_frozen(plan, audit):
    if digest(encode(plan)) != PLAN_SHA256 or digest(encode(audit)) != plan["diagnostic_sha256"]:
        raise ValueError("Frozen continuation plan or Full diagnostic changed")
    expected = protocol(audit, plan["start"], plan["training"], plan["coverage"])
    if encode(expected) != encode(plan):
        raise ValueError("Continuation settings differ from the frozen plan")


def review(cohorts, arms):
    """Apply the frozen rule to verified final Dev summaries, never to a Train monitor.

    The caller checks artifact identities, paired histories and raw scores before
    aggregation, including the 10% point. Intervals are reported separately.
    """
    if set(arms) != set(ARMS):
        raise ValueError("Both continuation arms are required")
    results = {}
    for name, arm in arms.items():
        gap = arm["log_odds_gap"]
        if arm["update"] != UPDATES or type(gap) not in (int, float) or not isfinite(gap):
            raise ValueError("Expected final update and finite mean log-odds contrast")
        episodes = arm["episodes"]
        verdict = dev_targets(cohorts, episodes, arm["risk"])
        extra = {
            "observable_recovery": _numerator(episodes, "recovery_rate", 14) >= RECOVERY,
            "episode_format_errors": _numerator(
                episodes["format"], "episode_format_error_rate", 200
            )
            <= FORMAT_ERRORS,
        }
        results[name] = {
            **verdict,
            "extra_guards": extra,
            "behavior_pass": verdict["target_met"] and all(extra.values()),
        }
    stronger = arms["decision_weighted"]["log_odds_gap"] > max(
        FULL_GAP, arms["continued_full"]["log_odds_gap"]
    )
    include = stronger and results["decision_weighted"]["behavior_pass"]
    return {
        "arms": results,
        "mechanism_pass": stronger,
        "test_arms": [*ORIGINAL_TEST, *(["decision_weighted"] if include else [])],
    }
