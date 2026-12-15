"""Execute mixed SFT conversations as serialized, independently of teacher generation."""

import json

from ..agents.prompts import initial_messages
from ..agents.schemas import validate_action
from ..benchmark import store
from ..policies import run_policy
from ..scenario import Settings, sample_fault
from .coverage import inspect_demo, risk_band
from .dialogue import _FRESHNESS, TEACHER, Demonstration
from .mix import STREAMS, mix_case
from .supervision import message_weights, supervision


def replay_example(example: dict, row: dict) -> int:
    """Return the assistant call count after checking the dialogue and private audit row."""
    try:
        return _replay(example, row)
    except (KeyError, TypeError, IndexError, StopIteration) as exc:
        raise ValueError("Malformed SFT example or audit row") from exc


def _replay(example, row):
    case = mix_case(row["stream"], row["index"])
    env = store.open_case({**vars(case), "snapshot_sha256": row["snapshot_sha256"]})
    task = env.reset()
    lesson = STREAMS[row["stream"]].lesson
    prompt = "verify" if lesson == "verify" else "standard"
    expected = initial_messages(task, prompt, guidance="pagination")
    if lesson == "freshness":
        expected[0]["content"] += "\n\n" + _FRESHNESS

    messages = example["messages"]
    if set(example) != {"messages", "loss"} or not isinstance(messages, list):
        raise ValueError("Unexpected SFT fields")
    if messages[:2] != expected or len(messages) < 3 or len(messages) % 2 != 1:
        raise ValueError("Invalid SFT prompt or turn sequence")

    reasons, history = [], []
    for i in range(2, len(messages), 2):
        turn = i // 2
        action = messages[i]["tool_calls"][0]["function"]
        validate_action(action, task["op"], tool_version="clarified")
        call = {"id": f"call_{turn}", "type": "function", "function": action}
        if messages[i] != {"role": "assistant", "content": "", "tool_calls": [call]}:
            raise ValueError(f"Invalid assistant message at turn {turn}")
        reasons.append(supervision(task, lesson, history, action))
        step = env.step(action, schema_validated=True)
        if "error" in step["observation"] or step["done"] != (i == len(messages) - 1):
            raise ValueError(f"Failed call or unexpected termination at turn {turn}")
        if step["done"]:
            break

        feedback = {
            "observation": step["observation"],
            "remaining_budget": step["remaining_budget"],
            "remaining_calls": task["max_tool_calls"] - turn,
            "remaining_tokens": task["max_generation_tokens"],  # Scripted, pre-tokenization.
        }
        tool = {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(feedback, separators=(",", ":")),
        }
        if messages[i + 1] != tool:
            raise ValueError(f"Tool feedback mismatch at turn {turn}")
        history.append({"action": action, **feedback})

    # Compare canonical JSON so true/false cannot pass as numeric weights or indices.
    loss = message_weights(messages, reasons, include_weighted=True)
    if store.encode(example["loss"]) != store.encode(loss):
        raise ValueError("SFT message weights differ from replay")

    demo = Demonstration(messages, reasons, env.trace)
    info = step["info"]
    reference = run_policy(env, "verify")["info"]
    cost = reference["execution_cost"]
    if not reference["success"] or not info["success"] or info["execution_cost"] > 2 * cost:
        raise ValueError("Replayed SFT example failed grading or cost limit")

    cfg = Settings(**case.options)
    fault = sample_fault(cfg) if cfg.fault == "sample" else cfg.fault
    family = "clean" if fault == "clean" else "recoverable"
    if fault.startswith("unrecoverable"):
        family = "unrecoverable"
    fields = {
        "task_id": case.task_id,
        "lesson": lesson,
        "teacher": TEACHER[lesson],
        "family": family,
        "fault": fault,
        "risk": task["failure_rate"],
        "risk_band": risk_band(task["failure_rate"]),
        "count_price": task["costs"]["count_orders"],
        "budget_tier": cfg.budget,
        "final_reward": step["reward"],
        "verify_cost": cost,
        "admissible": True,
        "clean_calls": True,
        "selected": True,
        **info,
        **inspect_demo(task, demo, fault),
    }
    for key, value in fields.items():
        if store.encode(row[key]) != store.encode(value):
            raise ValueError(f"SFT audit mismatch in {key}")
    return len(reasons)
