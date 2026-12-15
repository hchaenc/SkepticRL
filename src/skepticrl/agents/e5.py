"""Prespecified, paired interface generalization on a subset of the ID Test design."""

from collections import Counter, defaultdict
from pathlib import Path

from ..benchmark import store
from ..benchmark.generator import cases
from ..env import make
from ..evaluation.comparison import compare_prompt
from ..models.base import Backend
from ..scenario import RISK_GRID
from ..training.dialogue import json_line
from .batch import RunConfig, _episode
from .loop import RETRY_INSTRUCTION
from .perturb import ARMS, PerturbedBackend, protocol_spec, public_messages, public_tools
from .prompts import initial_messages
from .protocol import PROTOCOL, TEMPERATURE
from .schemas import tools_for

CONDITIONS = ("baseline", *ARMS)
SEED = 42
DRAWS = 1000
CONFIG = RunConfig(
    backend="vllm", prompt="standard", guidance="pagination", tool_version="clarified", seed=SEED
)


def cohort() -> list:
    """Use design fields only. Do not open worlds, resolve sampled faults or score Test."""
    plan = cases("test")
    strata = defaultdict(list)
    for case in plan:
        track, options = case.track, case.options
        if track == "deployment":
            strata[track, options["failure_rate"]].append(case.task_id)
        elif track == "observable":
            strata[track, options["fault"]].append(case.task_id)
        elif options["fault"] in ("stale", "truncation"):
            strata[track, options["fault"]].append(case.group_id)
    selected = set()
    for (track, _), units in strata.items():
        size = 15 if track == "paired" else 10
        units.sort(key=lambda unit: store.digest(f"{SEED}:{unit}".encode()))
        selected.update(units[:size])
    result = [c for c in plan if (c.group_id or c.task_id) in selected]
    groups = Counter(c.group_id for c in result if c.track == "paired")
    risks = Counter(c.options["failure_rate"] for c in result if c.track == "deployment")
    if (
        len(result) != 220
        or len(groups) != 30
        or set(groups.values()) != {3}
        or risks != dict.fromkeys(RISK_GRID, 10)
    ):
        raise ValueError("Incomplete E5 holdout design")
    return result


def freeze_e5() -> tuple[list[str], dict]:
    plan = cohort()
    ids = [case.task_id for case in plan]
    task = make(seed=7).reset()
    messages = initial_messages(task, CONFIG.prompt, guidance=CONFIG.guidance)
    fingerprints = {}
    for arm in CONDITIONS:
        tools = tools_for("clarified") if arm == "baseline" else public_tools(arm)
        prompt = messages if arm == "baseline" else public_messages(messages, arm)
        # The tokenizer consumes dictionary insertion order in the schema.
        fingerprints[arm] = store.digest(json_line([tools, prompt, RETRY_INSTRUCTION]))
    return ids, {
        "dataset": {"split": "test", "version": store.VERSION, "sha256": store.PINS["test"]},
        "selection_sha256": store.digest(store.encode(ids)),
        "selection": "lowest SHA-256 of 42:unit within stratum, then original manifest order",
        "deployment_per_risk": 10,
        "observable_per_type": 10,
        "triplets_per_fault_family": 15,
        "tracks": dict(Counter(c.track for c in plan)),
        "episodes_per_checkpoint": len(ids) * len(CONDITIONS),
        "checkpoints": ["base", "sft-full", "sft-selective", "grpo"],
        "protocol": PROTOCOL,
        "prompt": CONFIG.prompt,
        "guidance": CONFIG.guidance,
        "tool_version": CONFIG.tool_version,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "enable_thinking": CONFIG.enable_thinking,
        "max_tokens": CONFIG.max_tokens,
        "format_retries": CONFIG.format_retries,
        "limits": {
            k: task[k]
            for k in ("max_generation_tokens", "max_tool_calls", "max_repeats", "penalty")
        },
        "conditions": list(CONDITIONS),
        "interface_sha256": fingerprints,
        "transformations_sha256": store.digest(store.encode(protocol_spec())),
        "primary": "D minus baseline mean reward on deployment only",
        "secondary": [
            "pdsr",
            "success_rate",
            "mean_cost",
            "format_error_rate",
            "conditional_decision_success",
            "recovery_rate",
            "abstention_recall",
        ],
        "bootstrap": {
            "paired": True,
            "within_track": True,
            "whole_triplets": True,
            "draws": DRAWS,
            "seed": SEED,
            "percentiles": [2.5, 97.5],
        },
        "model_selection": False,
    }


def evaluate_e5(root: Path, backend: Backend, frozen: dict):
    """Yield one complete matrix for a final checkpoint. Never run this during the freeze."""
    ids, spec = freeze_e5()
    if store.encode(spec) != store.encode(frozen):
        raise ValueError("E5 protocol drift")
    _, records = store.load_split(root, "test")
    indexed = {record["task_id"]: record for record in records}
    for arm in CONDITIONS:
        client = backend if arm == "baseline" else PerturbedBackend(backend, arm)
        for task_id in ids:
            item = _episode(indexed[task_id], CONFIG.prompt, CONFIG, client, split="test")
            yield arm, item["row"]


def compare_e5(results) -> dict:
    """Require all five conditions and the original task IDs, including failed calls."""
    expected = {case.task_id: (case.track, case.group_id) for case in cohort()}
    arms = {arm: [] for arm in CONDITIONS}
    for arm, row in results:
        if (
            arm not in arms
            or row["split"] != "test"
            or row["policy"] != CONFIG.prompt
            or expected.get(row["task_id"]) != (row["track"], row["group_id"])
        ):
            raise ValueError("Unexpected E5 condition or task")
        arms[arm].append(row)
    if any(len(rows) != len(expected) for rows in arms.values()):
        raise ValueError("Incomplete E5 matrix")
    report = compare_prompt(arms, resamples=DRAWS, seed=SEED)
    report["pairs"] = [pair for pair in report["pairs"] if pair["left"] == "baseline"]
    return report
