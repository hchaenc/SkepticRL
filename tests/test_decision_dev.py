"""Dev first-decision checks on a synthetic clean prefix. No private data required."""

import json
from collections import Counter
from hashlib import sha256

import pytest

from skepticrl.agents import compact, compact_risk, risk_pairs
from skepticrl.benchmark.store import _snapshot, digest, encode
from skepticrl.env import make
from skepticrl.models import hf_behavior
from skepticrl.training import decision_dev as dev
from skepticrl.training.dialogue import json_line
from skepticrl.training.qwen_tokens import EOS


class _Tokenizer:
    text = '<tool_call>\n{"name": "get_metadata", "arguments": {}}\n</tool_call>'

    def __len__(self):
        return EOS + 1

    def apply_chat_template(self, *args, **kwargs):
        return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, *args, **kwargs):
        return [7, 8]

    def decode(self, *args, **kwargs):
        return self.text


@pytest.fixture
def point(monkeypatch):
    tok = _Tokenizer()
    opts = {"seed": 117, "fault": "clean", "visible": 201, "budget": "wide"}
    case = {
        "task_id": "fixture",
        "options": opts,
        "track": "deployment",
        "snapshot_sha256": _snapshot(make(**opts)),
    }

    def inputs(root, profile):
        assert profile == "dev"
        return {"dev_episodes_per_arm": 200}, [], [case]

    monkeypatch.setattr(compact, "_inputs", inputs)
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([1] * 124, 101))
    return case, tok


def test_stream_requires_verified_wire_and_leaves_original_world_intact(point, monkeypatch):
    case, tok = point
    with pytest.raises(ValueError, match="frozen Dev histories"):
        next(dev.dev_points(tokenizer=tok))
    panel = compact_risk._panel(json_line(case), tok)
    sha = sha256(b"".join(json_line(vars(prompt)) for prompt, _ in panel.values()))
    monkeypatch.setattr(compact_risk, "RISK_PROMPTS_SHA256", sha.hexdigest())
    rows = list(dev.dev_points(tokenizer=tok))
    assert [prompt.failure_rate for prompt, *_ in rows] == [0.01, 0.1, 0.8]
    for prompt, env, control, reference in rows:
        assert len(env.trace) == 4  # three pages and one merge, no teacher decision
        assert prompt.messages[2:] == rows[0][0].messages[2:]
        assert json.loads(prompt.messages[1]["content"])["failure_rate"] == prompt.failure_rate
        assert control in ("compute", "count_orders", "query_replica")
        assert reference is None


def test_archived_greedy_replays_every_decision_before_first_yield(tmp_path, monkeypatch, point):
    case, tok = point
    monkeypatch.setattr(dev, "_runtime", lambda *args: ("run", ""))

    class Backend:
        def __init__(self):
            self.last_raw = {"text": tok.text, "token_ids": [1, EOS]}

        def generate(self, messages, tools, *, max_tokens, seed):
            return hf_behavior.decode_completion(tok, [1, EOS], 2, max_tokens)

    folder = tmp_path / "full"
    folder.mkdir()
    hashes = []
    for index, risk in enumerate(compact_risk.RISK_LEVELS, start=200):
        data = compact_risk.risk_row(case, risk, Backend(), tokenizer=tok)
        _, sha = compact._slot(
            folder / f"{index:04d}.json.gz",
            ["run", "full", case["task_id"], risk],
            True,
            lambda saved, d=data: d,
        )
        hashes.append(sha)
    with pytest.raises(ValueError, match="Full greedy choices"):
        next(dev.dev_points(tokenizer=tok, archive=tmp_path))
    monkeypatch.setattr(dev, "_FULL_RISK", digest(encode(hashes)))
    points = dev.dev_points(tokenizer=tok, archive=tmp_path)
    assert [r for *_, r in points] == ["get_metadata"] * 3
    (folder / "0202.json.gz").unlink()
    with pytest.raises(ValueError, match="Missing compact result"):
        next(dev.dev_points(tokenizer=tok, archive=tmp_path))


@pytest.mark.parametrize("prior", [0.1, 0.05])
def test_overlap_replays_bound_episodes_at_original_prior(tmp_path, monkeypatch, point, prior):
    case, tok = point
    case["options"]["failure_rate"] = prior
    case["snapshot_sha256"] = _snapshot(make(**case["options"]))
    spec = {"dev_episodes_per_arm": 1, "cohorts": {"risk": {"overlap_with_dev200": 1}}}
    monkeypatch.setattr(compact, "_inputs", lambda *args: (spec, [case], [case]))

    def prefix(tokenizer, messages, tools):
        return [7, round(100 * json.loads(messages[1]["content"])["failure_rate"])]

    monkeypatch.setattr(hf_behavior, "prompt_ids", prefix)
    # Isolate the overlap logic from the already tested single-turn and episode decoders.
    panel = compact_risk._panel(json_line(case), tok)
    monkeypatch.setattr(compact, "_dev_row", lambda *args: args[-1])
    monkeypatch.setattr(compact_risk, "replay_risk", lambda case, p, row, **kw: row)
    folder = tmp_path / "full"
    folder.mkdir()

    def turn(tool):
        calls = [{"function": {"name": tool, "arguments": "{}"}}]
        return {
            "reply": {"message": {"tool_calls": calls}},
            "prefix_sha256": digest(encode([7, round(100 * prior)])),
        }

    episode = {"turns": [turn("query_orders"), turn("merge"), turn("compute")]}
    hashes = []
    for index, level in enumerate([None, *panel]):
        row = episode if level is None else {"turn": turn("compute"), "outcome": "compute"}
        _, sha = compact._slot(
            folder / f"{index:04d}.json.gz",
            ["run", "full", case["task_id"], level],
            True,
            lambda saved, data=row: data,
        )
        hashes.append(sha)

    counts = Counter()
    with pytest.raises(ValueError, match="require the original Full archive"):
        next(dev.dev_points(tokenizer=tok, overlap=counts))
    monkeypatch.setattr(dev, "_FULL_RISK", digest(encode(hashes[1:])))
    monkeypatch.setattr(dev, "_runtime", lambda *args: ("run", "wrong"))
    with pytest.raises(ValueError, match="Full episodes differ"):
        next(dev.dev_points(tokenizer=tok, archive=tmp_path, overlap=counts))
    assert not counts
    monkeypatch.setattr(dev, "_runtime", lambda *args: ("run", digest(encode(hashes))))
    next(dev.dev_points(tokenizer=tok, archive=tmp_path, overlap=counts))
    expected = int(prior in panel)
    assert dict(counts) == {
        "episodes": 1,
        "same_prefix": 1,
        "grid_overlap": expected,
        "same_action": expected,
    }


def test_runtime_rejects_foreign_archive(tmp_path):
    experiment = {"profile": "dev", "backend": "hf", "plan_sha256": "fixture"}
    meta = {
        "runtime": {**hf_behavior.STACK, "gpu": "fixture", "uuid": "GPU-fixture"},
        "shards": hf_behavior.SHARDS,
        "experiment_sha256": digest(encode(experiment)),
    }
    for name, data in {
        "experiment": experiment,
        "runtime": meta,
        "complete": {"runtime_sha256": digest(encode(meta))},
    }.items():
        (tmp_path / f"{name}.json").write_bytes(encode(data))
    with pytest.raises(ValueError, match="original HF"):
        dev._runtime(tmp_path, {"sha256": "fixture"})
