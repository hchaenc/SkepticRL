"""Frozen Dev cohorts and resumable, bounded-concurrency agent evaluation."""

import gzip
import json
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from ..benchmark.store import digest, encode, load_split, open_case, prepare, split_path
from ..env import OrdersEnv, make
from ..evaluation.agent_report import write_agent_report
from ..evaluation.replay import episode_behavior
from ..evaluation.runner import episode_row
from ..models.base import Backend, BackendError
from ..models.mock import MockBackend
from ..models.vllm import VLLMBackend
from ..scenario import RISK_GRID
from .loop import RETRY_INSTRUCTION, run_agent
from .prompts import GUIDANCE, PROMPTS, initial_messages, review_instruction
from .protocol import (
    ENABLE_THINKING,
    FORMAT_RETRIES,
    MAX_TOKENS,
    PROTOCOL,
    REFERENCE_MODEL,
    TEMPERATURE,
    validate_format_retries,
)
from .schemas import TOOL_VERSIONS, TOP_K_HINT, tools_for

PROFILES = ("smoke", "pilot", "remaining", "full")
BACKENDS = ("mock", "vllm", "compatible")


@dataclass(frozen=True)
class RunConfig:
    profile: str = "smoke"
    prompt: str = "all"
    backend: str = "mock"
    model: str = "Qwen/Qwen3-4B"
    base_url: str = "http://127.0.0.1:8000/v1"
    revision: str = "unspecified"
    run_id: str = "default"
    workers: int = 1
    max_tokens: int = MAX_TOKENS
    format_retries: int = FORMAT_RETRIES
    seed: int = 42
    timeout: float = 120
    retries: int = 2
    traces: bool = False
    usd_per_million: tuple[float, float] | None = None
    guidance: str = "baseline"
    tool_version: str = "baseline"
    enable_thinking: bool = ENABLE_THINKING
    sft_launch: dict | None = None
    sft_proof_sha256: str | None = None

    def __post_init__(self):
        validate_format_retries(self.format_retries)
        if self.profile not in PROFILES or self.backend not in BACKENDS:
            raise ValueError("Invalid profile or backend")
        if self.prompt not in (*PROMPTS, "all"):
            raise ValueError("Invalid prompt")
        if self.guidance not in GUIDANCE or self.tool_version not in TOOL_VERSIONS:
            raise ValueError("Invalid guidance or tool version")
        if type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean")
        if self.enable_thinking and self.backend != "vllm":
            raise ValueError("--thinking on requires --backend vllm")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", self.run_id):
            raise ValueError("Use a short run ID starting with a letter or digit")
        if self.workers < 1 or self.max_tokens < 1:
            raise ValueError("workers and max-tokens must be positive")
        if self.usd_per_million is not None and (
            self.backend == "mock"
            or len(self.usd_per_million) != 2
            or any(x < 0 or not isfinite(x) for x in self.usd_per_million)
        ):
            raise ValueError("Provide nonnegative input/output token prices for a real backend")

    def client(
        self,
        prompt: str,
        api_key: str | None,
        *,
        temperature: float = TEMPERATURE,
        top_p: float = 1.0,
    ) -> Backend:
        if self.backend == "mock":
            return MockBackend(prompt)
        return VLLMBackend(
            base_url=self.base_url,
            model=self.model,
            timeout=self.timeout,
            retries=self.retries,
            api_key=api_key,
            compatible=self.backend == "compatible",
            temperature=temperature,
            top_p=top_p,
            enable_thinking=self.enable_thinking,
            verify_model=self.backend == "vllm"
            and (
                self.model == REFERENCE_MODEL
                or self.sft_launch is not None
                or (
                    isinstance(self.model, str)
                    and self.model.startswith(("sft-full-", "sft-selective-"))
                )
            ),
        )


def pilot_cases(records: list[dict]) -> list[dict]:
    """Take fixed quotas in the already shuffled full Dev order, without outcome filtering."""
    groups = set()
    counts = Counter()
    selected = set()
    for case in records:
        options = case["options"]
        if case["track"] == "paired":
            family = options["fault"]
            if family in ("truncation", "stale") and counts[family] < 5:
                groups.add(case["group_id"])
                counts[family] += 1
            continue
        if case["track"] == "observable":
            key = options["fault"]
            quota = {"clean": 6, "duplicates": 7, "conflict": 7}[key]
        else:
            key = options["failure_rate"]
            quota = 5
        if counts[key] < quota:
            selected.add(case["task_id"])
            counts[key] += 1
    result = [c for c in records if c["group_id"] in groups or c["task_id"] in selected]
    if len(groups) != 10 or len(result) != 100 or any(counts[r] != 5 for r in RISK_GRID):
        raise ValueError("Pilot requires a full Dev split")
    return result


def remaining_cases(records: list[dict]) -> list[dict]:
    """Keep every full Dev task outside the frozen Pilot, in original manifest order."""
    if len(records) != 900 or len({c["task_id"] for c in records}) != 900:
        raise ValueError("Remaining requires a full Dev split with 900 unique tasks")
    pilot = pilot_cases(records)
    excluded = {c["task_id"] for c in pilot}
    result = [c for c in records if c["task_id"] not in excluded]
    groups = Counter(c["group_id"] for c in result if c["track"] == "paired")
    if (
        Counter(c["track"] for c in result) != {"paired": 270, "observable": 80, "deployment": 450}
        or len(groups) != 90
        or set(groups.values()) != {3}
        or any(c["group_id"] in groups for c in pilot)
    ):
        raise ValueError("Remaining requires 90 complete triplets and the full Dev quotas")
    return result


def selected_cases(profile: str, records: list[dict]) -> list[dict]:
    """Apply the same selection at inference and offline replay, after split verification."""
    if profile == "pilot":
        return pilot_cases(records)
    if profile == "remaining":
        return remaining_cases(records)
    if profile in ("smoke", "full"):
        return records
    raise ValueError(f"Unknown Dev profile {profile!r}")


def _settings(cfg: RunConfig, manifest: dict, records: list[dict]) -> dict:
    # A changed prompt, model, or cohort must never inherit an earlier model's scores.
    public = make(seed=7).reset()
    template = [initial_messages(public, name, guidance=cfg.guidance) for name in PROMPTS]
    instructions = [template, review_instruction(cfg.guidance), RETRY_INSTRUCTION]
    if cfg.tool_version == "clarified":
        instructions.append(TOP_K_HINT)
    return {
        "protocol": PROTOCOL,
        **({"sft_launch": cfg.sft_launch} if cfg.sft_launch is not None else {}),
        **({"sft_proof_sha256": cfg.sft_proof_sha256} if cfg.sft_proof_sha256 else {}),
        "format_retries": cfg.format_retries,
        "max_tool_calls": public["max_tool_calls"],
        "max_generation_tokens": public["max_generation_tokens"],
        "max_repeats": public["max_repeats"],
        "penalty": public["penalty"],
        "dataset": manifest,
        "profile": cfg.profile,
        "n": len(records),
        "selection_sha256": digest(encode([c["task_id"] for c in records])),
        "guidance": cfg.guidance,
        "tool_version": cfg.tool_version,
        "prompts_sha256": digest(encode(instructions)),
        "tools_sha256": digest(encode(tools_for(cfg.tool_version))),
        "backend": cfg.backend,
        "model": "scripted-fixture" if cfg.backend == "mock" else cfg.model,
        # Keep the original 4B mock fingerprint while isolating the reference rehearsal.
        **(
            {"reference_model": cfg.model}
            if cfg.backend == "mock" and cfg.model == REFERENCE_MODEL
            else {}
        ),
        "revision": cfg.revision,
        "endpoint_sha256": digest(cfg.base_url.rstrip("/").encode())
        if cfg.backend != "mock"
        else None,
        "temperature": TEMPERATURE if cfg.backend != "mock" else None,
        "enable_thinking": cfg.enable_thinking if cfg.backend == "vllm" else None,
        "seed": cfg.seed,
        "max_tokens": cfg.max_tokens,
        "traces": cfg.traces,
    }


def _episode(
    record: dict,
    prompt: str,
    cfg: RunConfig,
    backend: Backend,
    *,
    env: OrdersEnv | None = None,
    split: str = "dev",
    sampling_seed: int | None = None,
) -> dict:
    if env is None:
        env = open_case(record)
    task = env.reset()
    # All siblings and all prompts receive the same sampling seed. Never send a ledger seed.
    if sampling_seed is None:
        unit = record["group_id"] or record["task_id"]
        sampling_seed = int(digest(encode([cfg.seed, unit]))[:8], 16) % (2**31)
    start = perf_counter()
    result = run_agent(
        env,
        backend,
        prompt,
        seed=sampling_seed,
        max_tokens=cfg.max_tokens,
        format_retries=cfg.format_retries,
        guidance=cfg.guidance,
        tool_version=cfg.tool_version,
    )
    latency = (perf_counter() - start) * 1000
    row = {
        "split": split,
        **{key: record[key] for key in ("task_id", "track", "group_id")},
        **episode_row(env, task, prompt, result["final"], latency),
        "behavior": episode_behavior(env),
        **{
            key: result[key]
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "passes",
                "format_errors",
                "format_retries",
                "first_attempt_valid",
                "format_recovered",
                "truncations",
            )
        },
        "finish_reason": result["turns"][-1]["finish_reason"],
    }
    item = {"row": row}
    if cfg.traces:
        item["trace"] = {
            "task_id": row["task_id"],
            "policy": prompt,
            "task": task,
            "turns": result["turns"],
            "trace": env.trace,
        }
    return item


def _parallel(jobs, workers, execute, progress):
    """Limit outstanding requests. Stop scheduling on transport errors or interruption."""
    completed, total = 0, len(jobs)
    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        while True:
            while len(pending) < workers and (job := next(jobs, None)) is not None:
                pending.add(pool.submit(execute, *job))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
                completed += 1
                if progress:
                    progress(completed, total)


def _save(path: Path, data: bytes):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)


def _read(path: Path, key: str, case: dict, prompt: str) -> dict:
    try:
        checkpoint = json.loads(path.read_bytes())
        item = checkpoint["item"]
        row = item["row"]
        if (
            checkpoint["sha256"] == digest(encode([key, item]))
            and row["policy"] == prompt
            and all(row[k] == case[k] for k in ("task_id", "group_id", "track"))
        ):
            return item
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    raise ValueError(f"Invalid episode checkpoint {path.name}")


def report_directory(root: Path, cfg: RunConfig) -> Path:
    source = split_path(root, "dev", small=cfg.profile == "smoke")
    return source.parent / "agents" / "dev" / cfg.profile / cfg.backend / cfg.run_id / cfg.prompt


def evaluate_agents(
    root: Path,
    cfg: RunConfig,
    *,
    api_key: str | None = None,
    resamples: int = 1000,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Resume by task and prompt. Only publish after the entire matrix verifies."""
    if resamples < 0 or resamples == 1:
        raise ValueError("Choose at least two bootstrap draws or zero")
    prompts = PROMPTS if cfg.prompt == "all" else (cfg.prompt,)
    clients = {p: cfg.client(p, api_key) for p in prompts}
    small = cfg.profile == "smoke"
    source = split_path(root, "dev", small)
    if not source.exists():
        prepare(root, "dev", small=small)
    manifest, cases = load_split(root, "dev", small=small)
    cases = selected_cases(cfg.profile, cases)
    settings = _settings(cfg, manifest, cases)
    key = digest(encode(settings))
    out = report_directory(root, cfg)
    path = out.parent
    path.mkdir(parents=True, exist_ok=True)
    config = path / "config.json"
    if config.exists():
        if config.read_bytes() != encode(settings) + b"\n":
            raise ValueError("Run configuration changed. Choose a new --run-id")
    else:
        _save(config, encode(settings) + b"\n")

    jobs = []
    for prompt in prompts:
        cache = path / "checkpoints" / prompt
        cache.mkdir(parents=True, exist_ok=True)
        for case in cases:
            file = cache / f"{case['task_id']}.json"
            jobs.append((file, case, prompt))

    def execute(file, case, prompt):
        if file.exists():
            _read(file, key, case, prompt)
            return
        try:
            item = _episode(case, prompt, cfg, clients[prompt])
        except BackendError as exc:
            raise BackendError(
                f"{exc}. Stopped at {prompt}/{case['task_id']}. Rerun to resume"
            ) from exc
        _save(file, encode({"item": item, "sha256": digest(encode([key, item]))}) + b"\n")

    _parallel(jobs, cfg.workers, execute, progress)
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path) as temp:
        work = Path(temp)
        rows = []
        archive = work / "traces.jsonl.gz"
        with gzip.open(archive, "wb") as log:
            for file, case, prompt in jobs:
                item = _read(file, key, case, prompt)
                rows.append(item["row"])
                if cfg.traces:
                    log.write(encode(item["trace"]) + b"\n")
        (work / "episodes.jsonl").write_bytes(b"".join(encode(r) + b"\n" for r in rows))
        write_agent_report(work, settings, rows, resamples=resamples, prices=cfg.usd_per_million)
        names = ["episodes.jsonl", "metrics.json", "report.md"]
        if cfg.traces:
            names.append(archive.name)
        run = {
            "config_sha256": key,
            "prompts": prompts,
            "episodes": len(rows),
            "sha256": {name: digest((work / name).read_bytes()) for name in names},
        }
        for name in names:
            (work / name).replace(out / name)
        _save(out / "run.json", encode(run) + b"\n")
    return out / "report.md"
