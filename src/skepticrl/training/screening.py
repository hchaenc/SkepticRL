"""Shared post-episode grading for the original pilot and mixed SFT lessons."""

from ..benchmark import store
from ..policies import run_policy
from ..scenario import Settings, sample_fault
from .coverage import inspect_demo, risk_band
from .dialogue import TEACHER, Demonstration, demonstrate


def screen(index: int, record: dict, lesson: str) -> tuple[dict, Demonstration]:
    """Run one preassigned lesson. Resolve sampled labels only for post-hoc auditing."""
    env = store.open_case(record)
    task = env.reset()
    demo = demonstrate(env, lesson)
    # Only the post-episode driver can see scenario labels, grades or reference cost.
    terminal = demo.trace[-1]
    info = terminal["info"]
    reference = run_policy(env, "verify")["info"]
    if not reference["success"]:
        raise ValueError("Invalid reference policy result")
    cap = 2 * reference["execution_cost"]
    cfg = Settings(**record["options"])
    fault = sample_fault(cfg) if cfg.fault == "sample" else cfg.fault
    family = "clean" if fault == "clean" else "recoverable"
    if fault.startswith("unrecoverable"):
        family = "unrecoverable"
    row = {
        "index": index,
        "task_id": record["task_id"],
        "snapshot_sha256": record["snapshot_sha256"],
        "lesson": lesson,
        "teacher": TEACHER[lesson],
        "family": family,
        "fault": fault,
        "risk": task["failure_rate"],
        "risk_band": risk_band(task["failure_rate"]),
        "count_price": task["costs"]["count_orders"],
        "budget_tier": record["options"]["budget"],
        **info,
        "final_reward": terminal["reward"],
        "verify_cost": reference["execution_cost"],
        "admissible": info["success"] and info["execution_cost"] <= cap,
        **inspect_demo(task, demo, fault),
    }
    return row, demo
