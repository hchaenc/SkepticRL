"""One fixed five-policy study. Smoke uses the disjoint synthetic Dev fixture."""

import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ..benchmark import store
from ..benchmark.store import digest, encode
from ..evaluation import final_report
from ..models import final_hf
from ..models.mock import MockBackend
from ..training import decision_gpu, grpo_preflight, probe_reference
from ..training.dialogue import json_line
from ..training.qwen_tokens import TOKENIZER_DIR, load_tokenizer
from . import compact, final_parallel, final_plan, risk_pairs, sft_eval
from .batch import _save
from .behavior_study import _bind, _check_hf
from .compact_plan import RISK_LEVELS

ROOT = Path("artifacts/bench")
_RUNS = {"mock": ("smoke", "mock"), "smoke": ("smoke", "hf"), "collect": ("test", "hf")}
_RULE = "adaptive_plus"


def verify(bundle, paired):
    """Check private inputs on CPU without opening any benchmark split."""
    spec = final_plan.plan()
    if final_hf.verify_bundle(bundle, paired) != spec["models"]:
        raise ValueError("Unexpected model identities")
    final_hf.verify_paired_tensors(paired)
    decision_gpu.reference(bundle)
    load_tokenizer(TOKENIZER_DIR)


def _cases(profile, root, spec):
    if profile == "smoke":
        design = store.cases("dev", small=True)
        data = store._audit(design)
        manifest = store._manifest("dev", True, design, data)
        records = [json.loads(line) for line in data.splitlines()]
    elif profile == "test":
        manifest, records = store.load_split(root, "test")
        if encode(manifest) != encode(spec["dataset"]):
            raise ValueError("Expected the published full ID Test manifest")
    else:
        raise ValueError("Invalid evaluation profile")
    ids = [r["task_id"] for r in records]
    groups = Counter(r["group_id"] for r in records if r["track"] == "paired")
    if (
        len(ids) != len(set(ids))
        or len(ids) != manifest["n"]
        or Counter(r["track"] for r in records) != manifest["tracks"]
        or len(groups) != manifest["groups"]
        or None in groups
        or set(groups.values()) != {3}
    ):
        raise ValueError("Expected distinct tasks and complete matched triplets")
    return manifest, records


def _cohort(records, tokenizer):
    """Determine eligibility without model responses. Only vary the public risk scalar."""
    excluded = Counter(dict.fromkeys(risk_pairs._EXCLUSIONS, 0))
    fingerprint = sha256()
    control = []
    for prompt, env in risk_pairs._matrix(records, excluded, tokenizer):
        if prompt.failure_rate not in RISK_LEVELS:
            continue
        fingerprint.update(json_line(vars(prompt)))
        outcome = risk_pairs._control(prompt.messages, env)
        control.append(
            {
                "task_id": prompt.task_id,
                "failure_rate": prompt.failure_rate,
                "outcome": outcome,
                "checked": outcome != "compute",
            }
        )
    selected = {row["task_id"] for row in control}
    sampled = [r for r in records if r["track"] == "deployment"]
    eligible = [r for r in sampled if r["task_id"] in selected]
    order = [(r["task_id"], p) for r in eligible for p in RISK_LEVELS]
    if (
        not eligible
        or len(eligible) + sum(excluded.values()) != len(sampled)
        or [(r["task_id"], r["failure_rate"]) for r in control] != order
    ):
        raise ValueError("Incomplete or misaligned risk histories")
    cohort = {
        "episodes": len(records),
        "selection_sha256": digest(encode([r["task_id"] for r in records])),
        "risk_histories": len(eligible),
        "risk_exclusions": dict(excluded),
        "risk_prompts_sha256": fingerprint.hexdigest(),
        "risk_decisions": len(control),
        "slots_per_model": len(records) + len(control),
    }
    return cohort, eligible, control


def _measure(model, ref):
    import torch

    with torch.inference_mode():
        return {p["name"]: probe_reference._score(model, p) for p in ref["probes"]}


def _probe(path, key, session, ref):
    """Gate every live Full load, and retain the original gate for portable CPU replay."""
    if session is not None:
        scores = _measure(session.model, ref)
        result = decision_gpu._gate(ref, scores)
        print(f"FULL PREFLIGHT PASS · RMSE {result['rmse']['full']:.5f}", flush=True)
    if path.exists():
        saved = json.loads(path.read_bytes())
        reduced = saved["reference"]
        scores = saved["scores"]
    elif session is not None:
        reduced = {
            "runtime": ref["runtime"],
            "probes": [{k: p[k] for k in ("name", "positions", "scores")} for p in ref["probes"]],
        }
    else:
        raise ValueError("Missing Full preflight")
    if digest(encode(reduced)) != grpo_preflight._SCORE_SHA256:
        raise ValueError("Unexpected Full reference vectors")
    decision_gpu._gate(reduced, scores)
    body = {"runtime_sha256": key, "reference": reduced, "scores": scores}
    return _bind(path, body, create=session is not None)


def _mode(command, out):
    start = out / "experiment.json"
    sealed = (out / "complete.json").exists()
    if command == "check" and not sealed:
        raise ValueError("Missing complete.json. Resume collection first.")
    if (out.exists() and any(out.iterdir())) and not start.exists():
        raise ValueError("Use an empty directory for a new study")
    saved = json.loads(start.read_bytes()) if start.exists() else None
    if command == "check":
        mode = (saved["profile"], saved["backend"])
    elif command in _RUNS:
        if sealed:
            raise ValueError("Already sealed. Use check for offline replay.")
        mode = _RUNS[command]
    else:
        raise ValueError("Unknown evaluation command")
    if mode not in _RUNS.values() or (
        saved is not None and (saved["profile"], saved["backend"]) != mode
    ):
        raise ValueError("Incompatible evaluation profile or backend")
    if saved is not None:
        if saved["plan_sha256"] != final_plan.PLAN_SHA256:
            raise ValueError("Archive is bound to another evaluation plan")
        started = {p.name for p in out.iterdir() if p.is_dir()}
        if started - set(final_hf.ARMS):
            raise ValueError("Unexpected policy directory")
        if started and not (out / "runtime.json").is_file():
            raise ValueError("Missing original runtime.json")
        if mode[1] == "hf" and started - {"base"} and not (out / "full-probe.json").is_file():
            raise ValueError("Missing original Full preflight")
    return mode


def status(out):
    """Progress counts only. Individual files and the seal are verified by check."""
    if (out / "parallel.json").is_file():
        header = json.loads((out / "parallel.json").read_bytes())
        expected = final_parallel.identity(header["run_id"], header["profile"], header["backend"])
        if encode(header) != encode(expected):
            raise ValueError("Unexpected parallel header")
        for i in range(final_parallel.COUNT):
            folder = final_parallel.directory(out, i)
            print(f"shard-{i}", end=" · ")
            if (folder / "experiment.json").is_file():
                _status_one(folder)
            else:
                print("Not started")
        print("Use merge for a complete four-shard replay")
        return
    _status_one(out)


def _status_one(out):
    experiment = json.loads((out / "experiment.json").read_bytes())
    if experiment["plan_sha256"] != final_plan.PLAN_SHA256:
        raise ValueError("Archive is bound to another evaluation plan")
    n = experiment.get("partition", experiment["cohort"])["slots_per_model"]
    print(f"{experiment['profile']} · {experiment['backend']} · files on disk")
    for arm in final_hf.ARMS:
        print(f"{arm} {sum(1 for _ in (out / arm).glob('*.json.gz'))}/{n}")
    print("Seal present" if (out / "complete.json").exists() else "Incomplete")


@dataclass
class _Panel:
    experiment: dict
    records: list
    eligible: list
    control: list

    def subset(self, part, index, run_id):
        info = part.metadata(len(self.records), index, run_id)
        return _Panel(
            {**self.experiment, "partition": info},
            [self.records[i] for i in part.episodes],
            [self.eligible[i] for i in part.histories],
            [self.control[i] for i in part.decisions],
        )


def _panel(profile, mode, root, tokenizer):
    manifest, records = _cases(profile, root, final_plan.plan())
    cohort, eligible, control = _cohort(records, tokenizer)
    experiment = {
        "plan_sha256": final_plan.PLAN_SHA256,
        "backend": mode,
        "profile": profile,
        "dataset": manifest,
        "cohort": cohort,
    }
    return _Panel(experiment, records, eligible, control)


def _evaluate(out, panel, tokenizer, *, collect=False, session=None, ref=None):
    """Always reconstruct the same slots and Adaptive+ control, including on CPU replay."""
    experiment = panel.experiment
    hf = experiment["backend"] == "hf"
    split = experiment["dataset"]["split"]
    records, eligible, control = panel.records, panel.eligible, panel.control
    experiment_sha = _bind(out / "experiment.json", experiment, create=collect)
    runtime_path = out / "runtime.json"
    if hf:
        if collect:
            meta = {
                "runtime": session.runtime,
                "shards": session.shards,
                "experiment_sha256": experiment_sha,
            }
        else:
            meta = json.loads(runtime_path.read_bytes())
        _check_hf(meta, experiment_sha)
    else:
        meta = {"fixture": "scripted-v1", "experiment_sha256": experiment_sha}
    key = _bind(runtime_path, meta, create=collect)
    episodes, decisions, hashes = {}, {}, {}
    probe = None
    for arm in final_hf.ARMS:
        backend = None
        if collect:
            backend = (
                session.backend(arm)
                if hf
                else MockBackend("verify" if arm in ("full", final_hf.PAIRED) else "standard")
            )
        if hf and arm == "full":
            probe = _probe(out / "full-probe.json", key, session, ref)
        episodes[arm], decisions[arm], hashes[arm] = compact._run_slots(
            out / arm,
            records,
            eligible,
            backend,
            tokenizer,
            hf,
            key,
            split=split,
            slot_indices=experiment.get("partition", {}).get("slots"),
        )
    episodes.update(sft_eval._script_rows(records, policies=(_RULE,), split=split))
    decisions[_RULE] = control
    hashes[_RULE] = digest(encode([episodes[_RULE], control]))
    order = [(r["task_id"], level) for r in eligible for level in RISK_LEVELS]
    roster = [(r["task_id"], split) for r in records]
    for name in (*final_hf.ARMS, _RULE):
        if [(row["task_id"], row["split"]) for row in episodes[name]] != roster or [
            (row["task_id"], row["failure_rate"]) for row in decisions[name]
        ] != order:
            raise ValueError(f"Unexpected episode or risk roster for {name}")
    seal = {"runtime_sha256": key, "full_probe_sha256": probe, "digests": hashes}
    completed = _bind(out / "complete.json", seal, create=collect)
    return completed, episodes, decisions, meta.get("runtime")


def _report(out, experiment, completed, episodes, decisions):
    result = {
        **experiment,
        "complete_sha256": completed,
        **final_report.summarize(episodes, decisions),
    }
    text = final_report.markdown(result)
    _save(out / "report.json", encode(result))
    _save(out / "report.md", text.encode())
    return result


@contextmanager
def _lock(out, *, create=False, wait=False):
    """Serialize one writer per directory, including across interrupted sessions."""
    import errno
    import fcntl
    import os
    import tempfile

    if create:
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not out.is_dir() or out.is_symlink():
        raise ValueError("Missing or linked evaluation directory")
    with ExitStack() as stack:
        descriptor = os.open(out, os.O_RDONLY)
        stack.callback(os.close, descriptor)
        flags = fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB)
        try:
            fcntl.flock(descriptor, flags)
        except OSError as exc:
            # Some network volumes cannot lock a read-only directory. All four
            # collectors run on one host. Never bypass a genuine lock conflict.
            if exc.errno not in (errno.EBADF, errno.EOPNOTSUPP, errno.EINVAL):
                raise
            key = digest(os.fsencode(out.resolve()))
            local = Path(tempfile.gettempdir()) / f"skepticrl-{os.getuid()}-{key}.lock"
            descriptor = os.open(local, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, descriptor)
            fcntl.flock(descriptor, flags)
        yield


def _start(out, command, shard, run_id):
    if command not in _RUNS:
        raise ValueError("Use merge to check all four shards")
    folder = final_parallel.directory(out, shard)
    header = final_parallel.identity(run_id, *_RUNS[command])
    # Serialize only the common header. Each process then holds its own directory lock.
    with _lock(out, create=True, wait=True):
        if (out / "complete.json").exists():
            raise ValueError("Already sealed. Use merge for offline replay.")
        _bind(out / "parallel.json", header, create=not any(out.iterdir()))
    return folder


def run(command, out, *, root=ROOT, bundle=None, paired=None, shard=None, run_id=None):
    if shard is not None:
        out = _start(out, command, shard, run_id)
    elif run_id is not None:
        raise ValueError("A run ID requires a shard")
    with _lock(out, create=command in _RUNS):
        profile, mode = _mode(command, out)
        start = out / "experiment.json"
        if start.exists() and ("partition" in json.loads(start.read_bytes())) != (
            shard is not None
        ):
            raise ValueError("Cannot mix serial and partitioned archives. Use merge for shards.")
        collect = command != "check"
        session = ref = None
        if mode == "hf" and collect:
            if not bundle or not paired:
                raise ValueError("Expected the SFT bundle and paired step-3 adapter")
            ref, _ = decision_gpu.reference(bundle)
            session = final_hf.Session(bundle, paired)
            tokenizer = session.tokenizer
        else:
            if bundle or paired:
                raise ValueError("Replay and mock require no model inputs")
            tokenizer = load_tokenizer(TOKENIZER_DIR)
        panel = _panel(profile, mode, root, tokenizer)
        if shard is not None:
            parts = final_parallel.layout(panel.records, panel.eligible)
            panel = panel.subset(parts[shard], shard, run_id)
        completed, episodes, decisions, _ = _evaluate(
            out, panel, tokenizer, collect=collect, session=session, ref=ref
        )
        if command == "collect" or shard is not None:
            # No provisional scores from Test or a single partition.
            return {"complete_sha256": completed}
        return _report(out, panel.experiment, completed, episodes, decisions)


def merge(out, *, profile, run_id, root=ROOT):
    """Replay exactly four sealed partitions, then bootstrap once in original manifest order."""
    if profile not in _RUNS:
        raise ValueError("Unknown parallel profile")
    mode = _RUNS[profile]
    header = final_parallel.identity(run_id, *mode)
    with ExitStack() as locks:
        locks.enter_context(_lock(out))
        _bind(out / "parallel.json", header, create=False)
        folders = [final_parallel.directory(out, i) for i in range(final_parallel.COUNT)]
        if {p for p in out.iterdir() if p.is_dir()} != set(folders):
            raise ValueError("Expected exactly four partition directories")
        for folder in folders:
            locks.enter_context(_lock(folder))
            if _mode("check", folder) != mode:
                raise ValueError("Incompatible shard profile")
        tokenizer = load_tokenizer(TOKENIZER_DIR)
        panel = _panel(*mode, root, tokenizer)
        parts = final_parallel.layout(panel.records, panel.eligible)
        seals, runs, risks = [], [], []
        devices = set()
        model = None
        for i, (folder, part) in enumerate(zip(folders, parts, strict=True)):
            subset = panel.subset(part, i, run_id)
            seal, arm_rows, arm_risk, runtime = _evaluate(folder, subset, tokenizer)
            if runtime is not None:
                model = model or runtime["gpu"]
                uuid = runtime["uuid"].lower()
                if runtime["gpu"] != model or uuid in devices:
                    raise ValueError("Expected four distinct GPUs of the same model")
                devices.add(uuid)
            seals.append(seal)
            runs.append(arm_rows)
            risks.append(arm_risk)
        names = (*final_hf.ARMS, _RULE)
        episodes = {
            name: final_parallel.ordered(
                [rows[name] for rows in runs], [p.episodes for p in parts], len(panel.records)
            )
            for name in names
        }
        decisions = {
            name: final_parallel.ordered(
                [rows[name] for rows in risks], [p.decisions for p in parts], len(panel.control)
            )
            for name in names
        }
        receipt = {**header, "shard_seals": seals}
        completed = _bind(out / "complete.json", receipt, create=True)
        return _report(out, panel.experiment, completed, episodes, decisions)
