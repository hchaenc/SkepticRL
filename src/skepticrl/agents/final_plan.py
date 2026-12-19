"""Precommit the ID Test comparison from public inputs only."""

import json
from pathlib import Path

from ..benchmark.store import PINS, VERSION, digest, encode
from ..models import final_hf
from ..training import grpo_preflight
from ..training.decision_plan import ORIGINAL_TEST
from ..training.grpo_protocol import GRPO
from ..training.qwen_tokens import LIBRARIES, TOKENIZER_FILES
from . import adapter_probe, compact, compact_plan, risk_pairs, sft_eval
from .batch import _settings

DATA = Path("docs/data")
PLAN_SHA256 = "35c18b2a1fe732330a3a0998ac59f8cf109284948f8725b4888bb3b92a64cd45"
_VERDICT = "bddb95ac3f6aca2743bd759840df8b0a1c26c5951018368a4057d404f8ec79ec"


def build():
    """Do not open, generate or count eligible Test histories at plan time."""
    verdict = json.loads((DATA / "decision-sft-dev.json").read_bytes())
    if (
        digest(encode(verdict)) != _VERDICT
        or verdict["admission"]["test_arms"] != list(ORIGINAL_TEST)
        or (*final_hf.ARMS, "adaptive_plus") != ORIGINAL_TEST
    ):
        raise ValueError("Week 4D.5 verdict or five-policy order changed")
    paired = json.loads((DATA / "grpo-paired-audit.json").read_bytes())
    if paired["reloaded_sha256"] != final_hf.PAIRED_TENSORS or paired["decision"] != "HOLD":
        raise ValueError("Expected the paired step-3 comparison from Week 4C")
    settings = _settings(compact.AB, {}, [])
    GRPO.check(compact.AB, settings)
    return {
        "schema": "id-test-v1",
        "admission_sha256": _VERDICT,
        "arms": list(ORIGINAL_TEST),
        "primary_model": "full",
        "mandatory_contrast": "paired_step_3_minus_full",
        "dataset": {
            "version": VERSION,
            "split": "test",
            "profile": "full",
            "n": 2200,
            "groups": 300,
            "tracks": {"paired": 900, "observable": 300, "deployment": 1000},
            "sha256": PINS["test"],
        },
        "models": final_hf.model_plan(),
        "full_probe_limits": dict(adapter_probe._LIMITS),
        "full_reference_sha256": grpo_preflight.REFERENCE_SHA256,
        "tokenizer": TOKENIZER_FILES,
        "tokenizer_versions": LIBRARIES,
        "decoding": {
            "prompt": compact.AB.prompt,
            "engine": "hf_bf16_sdpa_unmerged_greedy",
            **{
                k: settings[k]
                for k in (
                    "protocol",
                    "prompts_sha256",
                    "tools_sha256",
                    "guidance",
                    "tool_version",
                    "enable_thinking",
                    "temperature",
                    "seed",
                    "max_tokens",
                    "max_generation_tokens",
                    "max_repeats",
                    "max_tool_calls",
                    "penalty",
                    "format_retries",
                )
            },
        },
        "control": "adaptive_plus_public_replay",
        "risk": {
            "cohort": "all_eligible_clean_deployment_histories",
            "exclusions": list(risk_pairs._EXCLUSIONS),
            "levels": list(compact_plan.RISK_LEVELS),
            "format_retries": 0,
            "denominator": "all_eligible_including_invalid",
            "include_in_utility": False,
        },
        "analysis": {
            "primary": "mean_deployment_reward_including_failures",
            "pdsr": "all_three_successful",
            "differences": "right_minus_left",
            "intervals": "paired_percentile_95_by_track_whole_triplets_or_whole_risk_histories",
            "resamples": sft_eval._DRAWS,
            "seed": sft_eval._SEED,
        },
    }


def plan():
    expected = build()
    saved = json.loads((DATA / "id-test-plan.json").read_bytes())
    if digest(encode(saved)) != PLAN_SHA256 or encode(saved) != encode(expected):
        raise ValueError("Frozen ID Test plan or protocol changed")
    return expected
