"""Read-only offline diagnostics for published agent runs, including Week 2B.5."""

import gzip
import hashlib
import json
from pathlib import Path

from ..benchmark.store import digest, encode, load_split, open_case
from ..evaluation.agent_report import rate_table
from ..evaluation.behavior import BEHAVIOR_LABELS, behavior_metrics
from ..evaluation.replay import episode_behavior, replay
from .batch import PROFILES, pilot_cases
from .prompts import PROMPTS


def audit_run(directory: Path, root: Path) -> dict:
    """Check the saved matrix against the frozen split before reporting any metrics."""
    run = json.loads((directory / "run.json").read_bytes())
    settings = json.loads((directory.parent / "config.json").read_bytes())
    if run["config_sha256"] != digest(encode(settings)):
        raise ValueError("Agent run configuration checksum mismatch")
    if not settings["traces"]:
        raise ValueError("Offline replay requires a run saved with --traces")
    episodes = directory / "episodes.jsonl"
    archive = directory / "traces.jsonl.gz"
    for path in (episodes, archive):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != run["sha256"].get(path.name):
                raise ValueError(f"Agent run checksum mismatch for {path.name}")

    profile = settings["profile"]
    prompts = run["prompts"]
    if profile not in PROFILES or not prompts or any(p not in PROMPTS for p in prompts):
        raise ValueError("Unknown profile or strategy")
    manifest, cases = load_split(root, "dev", small=profile == "smoke")
    if profile == "pilot":
        cases = pilot_cases(cases)
    if (
        len(set(prompts)) != len(prompts)
        or manifest != settings["dataset"]
        or settings["n"] != len(cases)
        or run["episodes"] != len(prompts) * len(cases)
        or digest(encode([c["task_id"] for c in cases])) != settings["selection_sha256"]
    ):
        raise ValueError("Cohort differs from the saved run")

    groups = {p: [] for p in prompts}
    jobs = ((p, c) for p in prompts for c in cases)
    with episodes.open("rb") as rows, gzip.open(archive, "rb") as log:
        for (prompt, case), line, raw in zip(jobs, rows, log, strict=True):
            row, saved = json.loads(line), json.loads(raw)
            env = open_case(case)
            if (
                any(x["policy"] != prompt or x["task_id"] != case["task_id"] for x in (row, saved))
                or saved["task"] != env.reset()
            ):
                raise ValueError("Trace does not match the expected task and prompt")
            final = replay(env, saved["trace"])
            flags = episode_behavior(env)
            if (
                row["outcome"] != final["info"]["outcome"]
                or row["success"] != final["info"]["success"]
                or row["reward"] != final["reward"]
                or ("behavior" in row and row["behavior"] != flags)
            ):
                raise ValueError("Episode diagnostics differ from the replay")
            groups[prompt].append({"behavior": flags})
    return {
        "episodes": run["episodes"],
        "config_sha256": run["config_sha256"],
        "behavior_metrics": {p: behavior_metrics(rows) for p, rows in groups.items()},
    }


def audit_command(args):
    try:
        report = audit_run(args.directory, args.root)
    except (KeyError, TypeError, IndexError, RuntimeError, EOFError) as exc:
        raise ValueError("Invalid or incomplete agent run") from exc
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"Replayed {report['episodes']} episodes offline.\n")
        print("\n".join(rate_table(report["behavior_metrics"], BEHAVIOR_LABELS)))
