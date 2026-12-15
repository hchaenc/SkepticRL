"""Read-only offline diagnostics for published agent runs, including Week 2B.5."""

import gzip
import hashlib
import json
import zlib
from contextlib import contextmanager
from pathlib import Path

from ..benchmark.store import digest, encode, load_split, open_case
from ..env import OrdersEnv
from ..evaluation.agent_report import rate_table
from ..evaluation.behavior import BEHAVIOR_LABELS, behavior_metrics
from ..evaluation.replay import episode_behavior, replay
from ..evaluation.runner import episode_row
from ..evaluation.skills import skill_flags
from .batch import PROFILES, selected_cases
from .prompts import PROMPTS


@contextmanager
def _verified_file(path: Path, checksums: dict):
    # Batch publication uses rename. Read the same file descriptor we verified.
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksums.get(path.name):
            raise ValueError(f"Agent run checksum mismatch for {path.name}")
        stream.seek(0)
        yield stream


def _turn_metrics(turns: list[dict], trace: list[dict]) -> dict:
    """Reconcile inference counters with the replay, never retaining assistant messages."""
    errors, passes = 0, 1
    for turn, event in zip(turns, trace, strict=True):
        action = event["action"]
        invalid = action["name"] == "format_error"
        draft = action["name"] == "review"
        expected = action["arguments"]["draft"] if draft else action
        if (
            any(
                type(turn[k]) is not int or turn[k] < 0
                for k in ("prompt_tokens", "completion_tokens")
            )
            or turn["completion_tokens"] != event["generated_tokens"]
            or turn["pass"] != passes
            or not isinstance(turn["finish_reason"], str)
            or (turn["format_error"] is not None) != invalid
            or (turn["finish_reason"] == "length" and not invalid)
            or turn["draft"] != draft
            or turn["action"] != ({} if invalid else expected)
        ):
            raise ValueError("Model turn differs from the replay")
        errors += invalid
        if draft and not event["done"]:
            passes += 1
    last_invalid = turns[-1]["format_error"] is not None
    return {
        "prompt_tokens": sum(t["prompt_tokens"] for t in turns),
        "completion_tokens": sum(t["completion_tokens"] for t in turns),
        "passes": passes,
        "format_errors": errors,
        "format_retries": errors - last_invalid,
        "format_recovered": errors > 0 and not last_invalid,
        "first_attempt_valid": turns[0]["format_error"] is None,
        "truncations": sum(t["finish_reason"] == "length" for t in turns),
        "finish_reason": turns[-1]["finish_reason"],
    }


def _verified_row(
    case: dict,
    prompt: str,
    row: dict,
    saved: dict,
    *,
    env: OrdersEnv | None = None,
    include_skills: bool = False,
) -> dict:
    if env is None:
        env = open_case(case)
    task = env.reset()
    if (
        any(x["policy"] != prompt or x["task_id"] != case["task_id"] for x in (row, saved))
        or saved["task"] != task
    ):
        raise ValueError("Trace does not match the expected task and prompt")
    final = replay(env, saved["trace"])
    flags = episode_behavior(env)
    if type(row["latency_ms"]) not in (int, float) or row["latency_ms"] < 0:
        raise ValueError("Invalid episode latency")
    expected = {
        "split": "dev",
        **{k: case[k] for k in ("track", "task_id", "group_id")},
        **episode_row(env, task, prompt, final, row["latency_ms"]),
        **_turn_metrics(saved["turns"], env.trace),
    }
    if "behavior" in row:  # Week 2B.5 lacked these fields.
        expected["behavior"] = flags
    if encode(row) != encode(expected):
        raise ValueError("Episode diagnostics differ from the replay")
    result = {**row, "behavior": flags, "actions": [s["action"]["name"] for s in env.trace]}
    if include_skills:
        result["skills"] = skill_flags(env.trace)
    return result


def _load_run(directory: Path, root: Path, *, include_skills: bool) -> dict:
    run = json.loads((directory / "run.json").read_bytes())
    settings = json.loads((directory.parent / "config.json").read_bytes())
    if run["config_sha256"] != digest(encode(settings)):
        raise ValueError("Agent run configuration checksum mismatch")
    if not settings["traces"]:
        raise ValueError("Offline replay requires a run saved with --traces")
    episodes = directory / "episodes.jsonl"
    archive = directory / "traces.jsonl.gz"

    profile = settings["profile"]
    prompts = run["prompts"]
    if profile not in PROFILES or not prompts or any(p not in PROMPTS for p in prompts):
        raise ValueError("Unknown profile or strategy")
    manifest, cases = load_split(root, "dev", small=profile == "smoke")
    cases = selected_cases(profile, cases)
    if (
        len(set(prompts)) != len(prompts)
        or manifest != settings["dataset"]
        or settings["n"] != len(cases)
        or run["episodes"] != len(prompts) * len(cases)
        or digest(encode([c["task_id"] for c in cases])) != settings["selection_sha256"]
    ):
        raise ValueError("Cohort differs from the saved run")

    verified = []
    jobs = ((p, c) for p in prompts for c in cases)
    with (
        _verified_file(episodes, run["sha256"]) as rows,
        _verified_file(archive, run["sha256"]) as compressed,
        gzip.GzipFile(fileobj=compressed, mode="rb") as log,
    ):
        for (prompt, case), line, raw in zip(jobs, rows, log, strict=True):
            verified.append(
                _verified_row(
                    case, prompt, json.loads(line), json.loads(raw), include_skills=include_skills
                )
            )
    return {
        "settings": settings,
        "prompts": prompts,
        "rows": verified,
        "config_sha256": run["config_sha256"],
        "episodes_sha256": run["sha256"][episodes.name],
        **({"traces_sha256": run["sha256"][archive.name]} if include_skills else {}),
    }


def load_audited_run(directory: Path, root: Path, *, include_skills: bool = False) -> dict:
    """Return the original configuration and replay-checked matrix without raw traces."""
    try:
        return _load_run(directory, root, include_skills=include_skills)
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        RuntimeError,
        EOFError,
        zlib.error,
    ) as exc:
        raise ValueError("Invalid or incomplete agent run") from exc


def audit_run(directory: Path, root: Path) -> dict:
    """Check the saved matrix against the frozen split before reporting any metrics."""
    loaded = load_audited_run(directory, root)
    groups = {p: [] for p in loaded["prompts"]}
    for row in loaded["rows"]:
        groups[row["policy"]].append(row)
    return {
        "episodes": len(loaded["rows"]),
        "config_sha256": loaded["config_sha256"],
        "behavior_metrics": {p: behavior_metrics(rows) for p, rows in groups.items()},
    }


def audit_command(args):
    report = audit_run(args.directory, args.root)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"Replayed {report['episodes']} episodes offline.\n")
        print("\n".join(rate_table(report["behavior_metrics"], BEHAVIOR_LABELS)))
