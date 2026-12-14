"""Exercise variants, checkpoint boundaries and post-hoc review without an HTTP server."""

import json
import sys
from copy import deepcopy
from dataclasses import replace

import pytest

from skepticrl import cli, make
from skepticrl.agents.audit import audit_run
from skepticrl.agents.batch import RunConfig, _settings, evaluate_agents
from skepticrl.agents.prompts import initial_messages, review_instruction
from skepticrl.agents.schemas import TOP_K_HINT, tools_for
from skepticrl.benchmark.store import digest, encode
from skepticrl.evaluation.replay import episode_behavior, replay
from skepticrl.models.mock import MockBackend
from skepticrl.models.vllm import VLLMBackend


def test_preflight_propagates_settings_and_repairs_top_k(monkeypatch, capsys):
    requests = []
    script = MockBackend("double_pass")
    sent_invalid = False

    def respond(client, payload):
        nonlocal sent_invalid
        request = json.loads(payload)
        requests.append(request)
        messages = request["messages"]
        choice = script.generate(messages, request["tools"], max_tokens=512, seed=42)
        message = choice.message
        fn = message["tool_calls"][0]["function"]
        if fn["name"] == "compute" and not sent_invalid:
            args = json.loads(fn["arguments"])
            assert args["op"] == "top_k"
            fn["arguments"] = json.dumps({**args, "k": "UNTRUSTED"})
            sent_invalid = True
        message["reasoning_content"] = "PRIVATE_REASONING"
        return 200, encode(
            {
                "choices": [{"message": message, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }
        )

    monkeypatch.setattr(VLLMBackend, "_post", respond)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "skepticrl",
            "agent",
            "--backend",
            "vllm",
            "--thinking",
            "on",
            "--preflight",
            "top_k",
            "--prompt",
            "double_pass",
            "--guidance",
            "enhanced",
            "--tool-version",
            "clarified",
        ],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["enable_thinking"] and result["fixture"] == "top_k"
    assert result["outcome"] == "correct_answer"
    assert result["format_recovered"] and result["format_retries"] == 1
    assert result["behavior"]["draft_copy_rate"]
    assert result["completion_tokens"] == 3 * len(requests)
    assert all(x["chat_template_kwargs"] == {"enable_thinking": True} for x in requests)
    assert all(x["tools"] == tools_for("clarified") for x in requests)
    task = make(seed=7, fault="clean", op="top_k", visible=100).reset()
    assert requests[0]["messages"] == initial_messages(task, "double_pass", guidance="enhanced")
    feedback = [json.loads(r["messages"][-1]["content"]) for r in requests[1:]]
    assert sum(f.get("reason") == TOP_K_HINT for f in feedback) == 1
    assert feedback[-1]["observation"]["review"] == review_instruction("enhanced")
    for hidden in ("UNTRUSTED", "PRIVATE_REASONING", "draft_success", "correction_rate"):
        assert hidden not in json.dumps(requests)


def test_multipage_preflight_and_thinking_restrictions(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "skepticrl",
            "agent",
            "--guidance",
            "pagination",
            "--preflight",
            "pagination",
        ],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["actions"].count("query_orders") == 3
    assert result["behavior"]["pagination_completion_rate"]
    assert result["enable_thinking"] is None
    for backend in ("mock", "compatible"):
        with pytest.raises(ValueError, match="vllm"):
            RunConfig(backend=backend, enable_thinking=True)
    for kwargs in ({"enable_thinking": 1}, {"tool_version": "bad"}, {"guidance": "bad"}):
        with pytest.raises(ValueError):
            RunConfig(backend="vllm", **kwargs)


def test_each_intervention_has_separate_settings():
    base = RunConfig(backend="vllm")
    settings = _settings(base, {}, [])
    assert (
        settings["prompts_sha256"]
        == "143ff26f0c20bb6d7a329269690690e2dddd5b7721e3066981211f429f945274"
    )
    assert settings["tools_sha256"] == digest(encode(tools_for()))
    for changes, expected in [
        ({"enable_thinking": True}, {"enable_thinking"}),
        ({"guidance": "pagination"}, {"guidance", "prompts_sha256"}),
        ({"guidance": "enhanced"}, {"guidance", "prompts_sha256"}),
        ({"tool_version": "clarified"}, {"tool_version", "tools_sha256", "prompts_sha256"}),
    ]:
        other = _settings(replace(base, **changes), {}, [])
        assert {k for k in settings if settings[k] != other[k]} == expected


def test_draft_cannot_use_a_receipt_created_later():
    env = make(op="count", visible=100, fault="clean")
    task = env.reset()
    env.step({"name": "query_orders", "arguments": {"filters": task["filters"]}})
    draft = {"name": "submit_answer", "arguments": {"value": 100, "evidence_handle": "h2"}}
    env.review(draft, generated_tokens=1)
    env.step({"name": "compute", "arguments": {"op": "count", "handle": "h1"}})
    assert env.step(draft)["info"]["success"]
    initial = deepcopy(env.trace)
    flags = episode_behavior(env)
    assert flags["draft_copy_rate"] and flags["correction_rate"] and env.trace == initial
    initial[0]["observation"]["next_cursor"] = "unissued"
    with pytest.raises(ValueError, match="Trace differs"):
        replay(make(op="count", visible=100, fault="clean"), initial)


def test_replay_matches_metrics_and_reads_old_reports_without_writing(
    tmp_path, monkeypatch, capsys
):
    cfg = RunConfig(prompt="double_pass", guidance="pagination", traces=True)
    out = evaluate_agents(tmp_path, cfg, resamples=0).parent
    report = json.loads((out / "metrics.json").read_bytes())
    assert "Failed draft corrected" in (out / "report.md").read_text()
    assert (
        report["tracks"]["observable"]["double_pass"]["behavior_metrics"]["verification_rate"] == 1
    )
    for other in (replace(cfg, guidance="baseline"), replace(cfg, tool_version="clarified")):
        with pytest.raises(ValueError, match="configuration"):
            evaluate_agents(tmp_path, other, resamples=0)
    assert audit_run(out, tmp_path)["behavior_metrics"] == report["behavior_metrics"]
    # Original runs have no behavior fields. Only logs and episode summaries are needed.
    rows = out / "episodes.jsonl"
    records = list(map(json.loads, rows.read_bytes().splitlines()))
    for row in records:
        row.pop("behavior")
    rows.write_bytes(b"".join(encode(row) + b"\n" for row in records))
    run = json.loads((out / "run.json").read_bytes())
    run["sha256"][rows.name] = digest(rows.read_bytes())
    (out / "run.json").write_bytes(encode(run))
    before = {f: f.read_bytes() for f in out.iterdir()}
    monkeypatch.setattr(
        MockBackend, "generate", lambda *a, **kw: pytest.fail("unexpected inference")
    )
    monkeypatch.setattr(
        sys, "argv", ["skepticrl", "agent-audit", str(out), "--root", str(tmp_path), "--json"]
    )
    cli.main()
    assert json.loads(capsys.readouterr().out)["behavior_metrics"] == report["behavior_metrics"]
    assert {f: f.read_bytes() for f in out.iterdir()} == before
    rows.write_bytes(b"")
    with pytest.raises(ValueError, match="checksum"):
        audit_run(out, tmp_path)


def test_metrics_without_saved_traces(tmp_path):
    cfg = RunConfig(prompt="verify", guidance="enhanced", tool_version="clarified")
    out = evaluate_agents(tmp_path, cfg, resamples=0).parent
    metrics = json.loads((out / "metrics.json").read_bytes())["behavior_metrics"]["verify"]
    assert metrics["pagination_completion_rate"] == metrics["verification_rate"] == 1
    assert metrics["correction_rate"] is None
    assert metrics["counts"]["verification_rate"] == {"numerator": 22, "denominator": 22}
    with pytest.raises(ValueError, match="--traces"):
        audit_run(out, tmp_path)
