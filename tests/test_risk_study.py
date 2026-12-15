"""Exercise both risk request families without any remote service or model assets."""

import argparse
import json
from collections import Counter
from dataclasses import replace

import pytest

from skepticrl.agents import risk_archive as archive
from skepticrl.agents import risk_pairs, risk_study
from skepticrl.agents.batch import RunConfig
from skepticrl.agents.risk_protocol import ARMS, WIDTH, projection, requests
from skepticrl.benchmark.store import _snapshot, encode
from skepticrl.env import make
from skepticrl.models.base import BackendError
from skepticrl.models.mock import MockBackend
from skepticrl.models.vllm import VLLMBackend


def _run(root, *argv):
    parser = argparse.ArgumentParser()
    risk_study.add_risk_command(parser.add_subparsers())
    args = parser.parse_args(["sft-risk", "--root", str(root), *argv])
    risk_study.risk_command(args)


def test_plan_offline_without_any_inputs(tmp_path, capsys):
    for scope, count in (("grid", 41880), ("endpoints", 8376)):
        _run(tmp_path, "--backend", "vllm", "--profile", "remaining", "--plan", "--scope", scope)
        report = json.loads(capsys.readouterr().out)
        assert (
            report["protocol_sha256"]
            == "daa2be7328970a41536b7bddec9875e71b9194765e2d34d31a4ea4a567efc979"
        )
        assert report["requests"] == {"greedy": 10470, "scores": count, "total": 10470 + count}
        assert report["greedy"]["format_retries"] == 0
        assert report["auxiliary"]["request"]["max_tokens"] == 1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "opts",
    [
        ["--workers", "0"],
        ["--proof", "proof.json"],
        ["--hourly-usd", "0.9"],
        ["--backend", "vllm", "--budget-usd", "nan", "--hourly-usd", "1"],
        ["--backend", "vllm", "--collect"],
        ["--backend", "vllm", "--base-url", "http://localhost/v1"],
        ["--backend", "vllm", "--collect", "--base-url", "http://localhost/v1"],
        ["--backend", "vllm", "--plan", "--launch", "a"],
        [],
    ],
)
def test_no_accidental_inference(tmp_path, opts):
    with pytest.raises(ValueError):
        _run(tmp_path, *opts)


def test_projections_are_driven_only_by_timings_and_fixed_costs():
    duration = {"greedy": 60, "scores": 240}
    grid = projection(duration, 1, 10)
    assert grid["recommended_scope"] == "grid"
    assert grid["estimates"]["grid"]["seconds"] == pytest.approx(300 * 349 / 6)
    assert grid["estimates"]["endpoints"]["seconds"] == pytest.approx((60 + 48) * 349 / 6)
    assert projection(duration, 1, 2)["recommended_scope"] == "endpoints"
    assert projection(duration, 1, 0.5)["recommended_scope"] is None


class _Tokenizer:
    def encode(self, text, **_):
        return [ord(c) for c in text]


@pytest.fixture
def local(monkeypatch, tmp_path):
    """Use real histories, unforced tools, HTTP codecs and filesystem with a tiny token stub."""
    records = []
    for i in range(6):
        opts = {"seed": 98 + i, "fault": "clean", "visible": 100, "budget": "wide"}
        records.append(
            {
                "task_id": f"private-{i}",
                "track": "deployment",
                "options": opts,
                "snapshot_sha256": _snapshot(make(**opts)),
            }
        )
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([1] * 12, 10))
    rows = list(risk_pairs._matrix(records, Counter(), _Tokenizer()))
    monkeypatch.setattr(risk_study, "inputs", lambda *args: (rows, None))
    monkeypatch.setattr(risk_study, "chat_ids", lambda row, t: [1, 2])
    monkeypatch.setattr(risk_study, "prepare", lambda *a, **kw: None)
    monkeypatch.setattr(
        archive,
        "probes",
        lambda row, t, prefix: {
            k: {
                "token_ids": prefix + [3] * n,
                "positions": list(range(len(prefix), len(prefix) + n)),
            }
            for k, n in WIDTH.items()
        },
    )
    configs = {
        arm: replace(
            RunConfig(),
            backend="vllm",
            model=arm,
            sft_launch={"sha256": "fixture"},
            sft_proof_sha256="verified",
        )
        for arm in ARMS
    }
    monkeypatch.setattr(risk_study, "evaluation_plan", lambda *args: (configs, {}))
    monkeypatch.setattr(risk_study, "checked_configs", lambda cfgs, *args: cfgs)
    calls = Counter()

    def transport(self, method, path, payload=None):
        calls[path] += 1
        if method == "GET":
            return 200, encode({"data": [{"id": self.model}]})
        request = json.loads(payload)
        assert request["model"] == self.model and request["temperature"] == 0
        if path == "/chat/completions":
            assert request["chat_template_kwargs"] == {"enable_thinking": False}
            assert request["seed"] == 42 and request["max_tokens"] == 512
            reply = MockBackend("standard").generate(
                request["messages"], request["tools"], max_tokens=512, seed=42
            )
            return 200, encode(
                {
                    "model": self.model,
                    "choices": [{"finish_reason": "tool_calls", "message": reply.message}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                }
            )
        assert path == "/completions" and request["prompt_logprobs"] == 1
        ids = request["prompt"]
        assert ids[:2] == [1, 2] and request["return_token_ids"]
        logs = [None] + [{str(tok): {"logprob": -2.0}, "42": {"logprob": -0.25}} for tok in ids[1:]]
        return 200, encode(
            {
                "model": self.model,
                "choices": [
                    {"finish_reason": "length", "prompt_token_ids": ids, "prompt_logprobs": logs}
                ],
            }
        )

    monkeypatch.setattr(VLLMBackend, "_request", transport)
    args = [
        "--backend",
        "vllm",
        "--checkpoints",
        "ckpt",
        "--launch",
        "launch",
        "--proof",
        "proof",
        "--workers",
        "1",
    ]
    return tmp_path / "risk-v1" / "vllm" / "fixture" / "smoke", args, calls


COLLECT = ["--collect", "--base-url", RunConfig.base_url]


def test_resume_mid_candidate_and_verify_offline(tmp_path, local, monkeypatch):
    path, args, calls = local
    original = archive._probe

    def fail(client, item):
        if calls["/completions"] == 2:
            raise BackendError("interrupt")
        return original(client, item)

    monkeypatch.setattr(archive, "_probe", fail)
    with pytest.raises(BackendError, match="interrupt"):
        _run(tmp_path, *args, *COLLECT)
    assert set(json.loads((path / "base-00000.json").read_bytes())["scores"]) == set(
        list(WIDTH)[:2]
    )
    assert not (path / "complete.json").exists() and not (path / "report").exists()
    with pytest.raises(ValueError, match="No complete"):
        _run(tmp_path, *args)
    for change in (["--scope", "endpoints"], ["--workers", "2"]):
        with pytest.raises(ValueError, match="configuration changed"):
            _run(tmp_path, *args, *COLLECT, *change)
    monkeypatch.setattr(archive, "_probe", original)
    _run(tmp_path, *args, *COLLECT)
    assert calls["/completions"] == 720 and calls["/chat/completions"] == 180
    assert len((path / "paired-deltas.jsonl").read_text().splitlines()) == 18
    summaries = path / "report"
    initial = {p.name: p.read_bytes() for p in summaries.iterdir()}
    result = json.loads(initial["risk.json"])
    assert result["seconds"] is None
    assert result["arms"]["base"]["continuous"]["high_minus_low"] == 0
    assert result["arms"]["full"]["continuous"]["by_risk"][0]["mean_probabilities"][
        "compute"
    ] == pytest.approx(0.13533528)
    for field in (
        b"private-",
        b'"task_id"',
        b'"messages"',
        b'"token_ids"',
        b'"prompt_token_ids"',
        b"127.0.0.1",
    ):
        assert field not in b"".join(initial.values())
    monkeypatch.setattr(VLLMBackend, "_request", lambda *a: pytest.fail("No repeated requests"))
    _run(tmp_path, *args)
    _run(tmp_path, *args, *COLLECT)
    assert initial == {p.name: p.read_bytes() for p in summaries.iterdir()}


@pytest.mark.parametrize(
    "issue", ["missing", "extra", "modified", "nonfinite", "width", "delta", "timing"]
)
def test_sealed_endpoints_fail_closed(tmp_path, local, issue):
    path, args, calls = local
    args += ["--scope", "endpoints"]
    _run(tmp_path, *args, *COLLECT)
    assert calls["/completions"] == requests("smoke", "endpoints")["scores"]
    assert calls["/chat/completions"] == 180
    report = json.loads((path / "report/risk.json").read_bytes())
    for a in report["arms"].values():
        assert len(a["greedy"]["by_risk"]) == 10 and len(a["continuous"]["by_risk"]) == 2
    item = path / "base-00000.json"
    if issue == "missing":
        item.unlink()
    elif issue == "extra":
        (path / "base-99999.json").write_bytes(item.read_bytes())
    elif issue == "delta":
        (path / "paired-deltas.jsonl").write_text("[]")
    elif issue == "timing":
        seal = path / "complete.json"
        ctx = json.loads(seal.read_bytes())
        ctx["seconds"]["greedy"] += 1
        seal.write_bytes(encode(ctx))
    else:
        data = json.loads(item.read_bytes())
        data.pop("sha256")
        data["scores"]["compute"] = {"modified": [-3], "width": [-3, -2], "nonfinite": [1.0]}[issue]
        item.write_bytes(archive.signed(data))
    with pytest.raises(ValueError, match="risk"):
        _run(tmp_path, *args)


def test_smoke_budget_replays_without_retiming(tmp_path, local):
    path, args, _ = local
    args += ["--hourly-usd", "1", "--budget-usd", "10"]
    _run(tmp_path, *args, *COLLECT)
    result = (path / "report/risk.json").read_bytes()
    assert json.loads(result)["projection"]["recommended_scope"] == "grid"
    assert json.loads(result)["requests_per_second"]["scores"] > 0
    _run(tmp_path, *args)
    assert (path / "report/risk.json").read_bytes() == result


def test_response_must_match_alias_and_supplied_token_ids(monkeypatch):
    client = VLLMBackend(base_url=RunConfig.base_url, model="expected")
    monkeypatch.setattr(client, "_check_model", lambda: None)
    for model, ids in [("wrong", [1, 2]), ("expected", [1, 3])]:
        body = encode(
            {
                "model": model,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "prompt_token_ids": ids,
                        "prompt_logprobs": [None, {"2": {"logprob": -0.1}}],
                    }
                ],
            }
        )
        monkeypatch.setattr(client, "_request", lambda *a, data=body: (200, data))
        with pytest.raises(BackendError, match="prompt"):
            archive._probe(client, {"token_ids": [1, 2], "positions": [1]})
