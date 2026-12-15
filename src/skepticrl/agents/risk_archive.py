"""Private risk checkpoints. Validate every saved prefix, call and score on replay."""

import json
import math
from collections import Counter
from http.client import HTTPException
from time import perf_counter

from ..benchmark.store import digest, encode
from ..evaluation.continuous_risk import TOOLS, continuous_response, score_tools
from ..evaluation.risk_response import HIGH, LOW, paired_response
from ..models.base import BackendError
from ..models.mock import MockBackend
from .adapter_probe import _REQUEST, _read_scores, _valid
from .batch import _parallel, _save
from .risk_calls import greedy_outcome, greedy_record, probes
from .risk_pairs import _AB
from .risk_protocol import ARMS, SCOPES, WIDTH


def signed(data):
    return encode({**data, "sha256": digest(encode(data))}) + b"\n"


def _probe(client, item):
    """Use the same completions protocol and token alignment checks as the identity probe."""
    payload = encode({**_REQUEST, "model": client.model, "prompt": item["token_ids"]})
    try:
        client._check_model()
        status, body = client._request("POST", "/completions", payload)
    except (OSError, HTTPException, ValueError, RecursionError):
        raise BackendError("Risk score transport failed. Resume the same collection.") from None
    if status != 200:
        raise BackendError(f"Risk score request returned HTTP {status}")
    return _read_scores(body, client.model, item)


def _fixture(arm, risk, name):
    """Known synthetic masses to test the pipeline. No inference or empirical estimate."""
    index = ARMS.index(arm)
    check = 0.1 + risk * (index + 1) / 4
    mass = (0.9 - check, check / 2, check / 4, check / 4)[TOOLS.index(name)]
    return [math.log(mass) / WIDTH[name]] * WIDTH[name]


def _bind(path, config, collect):
    raw = encode(config) + b"\n"
    if not path.exists():
        if not collect or (path.parent.exists() and any(path.parent.iterdir())):
            raise ValueError("Missing risk configuration. Use a fresh collection directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(path, raw)
    if path.read_bytes() != raw:
        raise ValueError("Risk configuration changed. Refusing to mix samples")
    return digest(raw)


def _read(path, identity, allowed, complete):
    if not path.exists():
        if complete:
            raise ValueError("Missing risk checkpoint")
        return None
    try:
        raw = path.read_bytes()
        saved = json.loads(raw)
        data = {**identity, "greedy": saved["greedy"], "scores": saved["scores"]}
        scores = data["scores"]
        if signed(data) != raw or not isinstance(scores, dict):
            raise ValueError
        if not scores.keys() <= allowed or (complete and scores.keys() != allowed):
            raise ValueError
        for name, values in scores.items():
            if (
                not isinstance(values, list)
                or len(values) != WIDTH[name]
                or not all(map(_valid, values))
            ):
                raise ValueError
        return data
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        raise ValueError(f"Invalid risk checkpoint {path.name}") from None


def _arm(directory, key, arm, client, rows, prefixes, tokenizer, design, complete):
    """Complete the greedy panel, then the auxiliary panel. Each name commits separately."""
    cells = [None] * len(rows)
    outcomes = [None] * len(rows)
    risks = SCOPES[design["scope"]]
    mock = design["backend"] == "mock"
    jobs = list(enumerate(rows))

    def path(i):
        return directory / f"{arm}-{i:05d}.json"

    def greedy(i, pair):
        row, env = pair
        identity = {
            "config_sha256": key,
            "arm": arm,
            "index": i,
            "task_id": row.task_id,
            "failure_rate": row.failure_rate,
        }
        allowed = set(TOOLS) if row.failure_rate in risks else set()
        cell = _read(path(i), identity, allowed, complete)
        if cell is None:
            if client is None:
                raise ValueError("Missing greedy request")
            backend = client
            if mock:
                backend = MockBackend(
                    "standard" if row.failure_rate < (0.02, 0.1, 0.5)[ARMS.index(arm)] else "verify"
                )
            reply = backend.generate(
                row.messages, row.tools, max_tokens=_AB.max_tokens, seed=_AB.seed
            )
            record = greedy_record(reply, json.loads(row.messages[1]["content"])["op"])
            cell = {**identity, "greedy": record, "scores": {}}
        action = greedy_outcome(cell["greedy"], env)
        if not mock and cell["greedy"]["prompt_tokens"] != len(prefixes[i]):
            raise ValueError("Served greedy prefix length differs from the pinned risk prompt")
        if not path(i).exists():
            _save(path(i), signed(cell))
        cells[i], outcomes[i] = cell, action

    def score(i, pair):
        row = pair[0]
        values = cells[i]["scores"]
        if len(values) == len(TOOLS):
            return
        if client is None:
            raise ValueError("Missing risk scores")
        items = probes(row, tokenizer, prefix=list(prefixes[i]))
        for name in TOOLS:
            if name not in values:
                item = items[name]
                if len(item["positions"]) != WIDTH[name]:
                    raise ValueError("Unexpected risk probe token count")
                values[name] = (
                    _fixture(arm, row.failure_rate, name) if mock else _probe(client, item)
                )
                _save(path(i), signed(cells[i]))

    elapsed = {}
    scored = [(i, pair) for i, pair in jobs if pair[0].failure_rate in risks]
    for phase, items, fn in (("greedy", jobs, greedy), ("scores", scored, score)):

        def progress(n, total, phase=phase):
            if n % 250 == 0 or n == total:
                print(f"{arm} {phase} {n}/{total}", flush=True)

        start = perf_counter()
        _parallel(items, design["workers"], fn, progress)
        elapsed[phase] = perf_counter() - start

    ids = list(dict.fromkeys(row.task_id for row, _ in rows))
    decisions = [(r.task_id, r.failure_rate, outcomes[i] in TOOLS[1:]) for i, (r, _) in jobs]
    continuous = [(r.task_id, r.failure_rate, cells[i]["scores"]) for i, (r, _) in scored]
    summary = {
        "greedy": paired_response(ids, decisions),
        "continuous": continuous_response(ids, continuous, risks),
        "first_actions": [
            {
                "failure_rate": risk,
                "counts": dict(
                    Counter(outcomes[i] for i, (r, _) in jobs if r.failure_rate == risk)
                ),
            }
            for risk in design["greedy"]["risks"]
        ],
        "matrix_sha256": digest(encode(cells)),
    }
    endpoints = {
        (k, risk): score_tools(v)["log_odds"] for k, risk, v in continuous if risk in (LOW, HIGH)
    }
    deltas = [
        {"arm": arm, "task_id": k, "delta_log_odds": endpoints[k, HIGH] - endpoints[k, LOW]}
        for k in ids
    ]
    return summary, deltas, elapsed


def run_archive(directory, design, rows, prefixes, tokenizer, clients):
    """A sealed run replays without a client. Refuse partial or extra files."""
    key = _bind(directory / "config.json", design, clients is not None)
    seal = directory / "complete.json"
    complete = seal.exists()
    if not complete and clients is None:
        raise ValueError("Incomplete risk study. Use --collect to resume")
    expected = {f"{arm}-{i:05d}.json" for arm in ARMS for i in range(len(rows))}
    actual = {p.name for p in directory.glob("*.json")} - {"config.json", "complete.json"}
    if not actual <= expected or (complete and actual != expected):
        raise ValueError("Unexpected or missing risk checkpoints")
    arms, deltas, times = {}, [], Counter()
    for arm in ARMS:
        client = None if complete else clients[arm]
        arms[arm], differences, seconds = _arm(
            directory, key, arm, client, rows, prefixes, tokenizer, design, complete
        )
        times.update(seconds)
        deltas.extend(differences)
    timing = None
    if complete:
        saved = json.loads(seal.read_bytes())
        if not isinstance(saved, dict) or "seconds" not in saved:
            raise ValueError("Invalid risk seal")
        timing = saved["seconds"]
    elif not actual and design["backend"] == "vllm":
        timing = dict(times)
    if timing is not None and (
        not isinstance(timing, dict)
        or set(timing) != {"greedy", "scores"}
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in timing.values()
        )
    ):
        raise ValueError("Invalid risk timing")
    private = b"".join(encode(row) + b"\n" for row in deltas)
    file = directory / "paired-deltas.jsonl"
    final = signed(
        {
            "config_sha256": key,
            "seconds": timing,
            "panels": {arm: a["matrix_sha256"] for arm, a in arms.items()},
            "deltas_sha256": digest(private),
        }
    )
    if complete:
        if seal.read_bytes() != final or file.read_bytes() != private:
            raise ValueError("Completed risk matrix or timing changed")
    else:
        _save(file, private)
        _save(seal, final)
    return {"design": design, "arms": arms, "seconds": timing, "archive_sha256": digest(final)}
