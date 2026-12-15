"""The small offline tests need neither a downloaded tokenizer nor a model."""

import json
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import pytest

from skepticrl.agents.schemas import tools_for
from skepticrl.training import qwen_tokens as qt
from skepticrl.training import token_export as export
from skepticrl.training.dialogue import json_line

HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
STOP = "<|im_end|>"


class TinyTokenizer:
    """One ID per character except EOS, with distinct current vs historical headers."""

    def apply_chat_template(
        self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking
    ):
        assert tools == tools_for("clarified")
        assert tokenize is False and enable_thinking is False
        history = messages if add_generation_prompt else messages[:-1]
        prompt = json.dumps(history) + HEADER
        if add_generation_prompt:
            return prompt
        fn = messages[-1]["tool_calls"][0]["function"]
        return prompt + "<tool_call>\n" + json.dumps(fn) + "\n</tool_call>" + STOP + "\n"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text.removesuffix(STOP))) + ([qt.EOS] if text.endswith(STOP) else [])


def sample():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    for index, name in enumerate(("query_orders", "compute", "submit_answer")):
        fn = {"name": name, "arguments": {"key": index}}
        call = {"type": "function", "id": str(index), "function": fn}
        msgs.append({"role": "assistant", "content": "", "tool_calls": [call]})
        if index < 2:
            content = {"observation": {"handle": f"h{index}"}, "remaining_tokens": qt.EPISODE}
            msgs.append(
                {"role": "tool", "tool_call_id": str(index), "content": json.dumps(content)}
            )
    loss = {arm: [0, 0, 1, 0, w, 0, 1] for arm, w in zip(qt.ARMS, (1, 0, 0.2), strict=True)}
    return {"messages": msgs, "loss": loss}


def render(row):
    return qt.tokenize_dialogue(row, tools_for("clarified"), TinyTokenizer())


def test_budget_charges_only_generated_tokens_including_masked_actions_and_eos():
    row = sample()
    before = deepcopy(row)
    updated, turns = render(row)
    assert row == before
    remaining = qt.EPISODE
    for index, turn in enumerate(turns):
        n = turn["prompt_length"]
        assert "".join(map(chr, turn["input_ids"][:n])) == (
            json.dumps(updated["messages"][: 2 * index + 2]) + HEADER
        )
        target = turn["input_ids"][n:]
        assert target[-1] == qt.EOS
        assert "".join(map(chr, target[:-1])).startswith("<tool_call>\n")
        remaining -= len(target)
        if index < 2:
            tool = json.loads(updated["messages"][2 * index + 3]["content"])
            assert tool == {"observation": {"handle": f"h{index}"}, "remaining_tokens": remaining}


@pytest.mark.parametrize(("arm", "weight"), [("full", 1), ("selective", 0), ("weighted", 0.2)])
def test_loss_is_target_only_and_fractional(arm, weight, tmp_path):
    _, turns = render(sample())
    for i, turn in enumerate(turns):
        data = qt.training_example(turn, arm)
        ids = data["input_ids"]
        start = turn["prompt_length"]
        w = weight if i == 1 else 1
        assert data["attention_mask"] == [1] * len(ids)
        assert data["labels"] == [v if j >= start and w else -100 for j, v in enumerate(ids)]
        assert data["loss_weights"] == [w if j >= start else 0 for j in range(len(ids))]
    path = tmp_path / "tokens.jsonl"
    path.write_bytes(json_line({"turns": turns}))
    examples = list(qt.training_examples(path, arm))
    assert len(examples) == (3 if weight else 2)
    assert examples[-1]["input_ids"] == turns[-1]["input_ids"]
    assert all(e["labels"][-1] == qt.EOS for e in examples)


def test_limit_edges():
    assert qt.check_limits(qt.CONTEXT - 512, 512, 512, True) == 0
    assert qt.check_limits(qt.CONTEXT - 20, 20, 20, True) == 0
    with pytest.raises(ValueError, match="context"):
        qt.check_limits(qt.CONTEXT - 511, 1, 600, True)
    for n, budget, terminal in [(513, 4096, True), (21, 20, True), (20, 20, False), (0, 20, True)]:
        with pytest.raises(ValueError, match="allowance"):
            qt.check_limits(100, n, budget, terminal)


@pytest.mark.parametrize(
    ("arm", "pos", "value"), [("full", 3, 1), ("weighted", 4, 1), ("selective", 6, 0)]
)
def test_bad_context_optional_or_terminal_weights_are_rejected(arm, pos, value):
    row = sample()
    row["loss"][arm][pos] = value
    with pytest.raises(ValueError, match="supervision"):
        render(row)


def test_rejects_changed_tool_signature_or_prefix(monkeypatch):
    original = TinyTokenizer.apply_chat_template

    def changed(*args, **kw):
        return original(*args, **kw).replace('"query_orders"', '"query_replica"')

    monkeypatch.setattr(TinyTokenizer, "apply_chat_template", changed)
    with pytest.raises(ValueError, match="teacher action"):
        render(sample())


def test_tokenizer_files_must_match_before_loading(tmp_path):
    for name in qt.TOKENIZER_FILES:
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        qt.load_tokenizer(tmp_path)


def fixture_export(source, monkeypatch):
    source.mkdir()
    (source / "sft.jsonl").write_bytes(json_line(sample()))
    (source / "tools.json").write_bytes(json_line(tools_for("clarified")))
    files = {k: sha256((source / k).read_bytes()).hexdigest() for k in ("tools.json", "sft.jsonl")}
    raw = json_line({"replayed": 1, "assistant_calls": 3, "files": files})
    (source / "manifest.json").write_bytes(raw)
    monkeypatch.setattr(export, "SOURCE_SHA256", sha256(raw).hexdigest())
    monkeypatch.setattr(export, "load_tokenizer", lambda _: TinyTokenizer())


def test_export_and_non_destructive_check(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "out"
    fixture_export(source, monkeypatch)
    with pytest.raises(ValueError, match="No existing"):
        export.export_tokens(dest, source=source, check=True)
    assert not dest.exists()
    report = export.export_tokens(dest, source=source)
    assert report["updated_tool_replies"] == 2
    assert report == export.export_tokens(dest, source=source, check=True)
    for arm in qt.ARMS:
        samples = list(qt.training_examples(dest / "tokens.jsonl", arm))
        weights = [w for s in samples for w in s["loss_weights"]]
        assert report["arms"][arm]["token_weight_sum"] == pytest.approx(sum(weights))
        assert report["arms"][arm]["labeled_tokens"] == sum(w > 0 for w in weights)
    (dest / "tokens.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        export.export_tokens(dest, source=source)
    assert (dest / "tokens.jsonl").read_bytes() == b"bad"


@pytest.mark.parametrize("name", ["manifest.json", "sft.jsonl", "tools.json"])
def test_corrupt_source_cannot_publish(tmp_path, monkeypatch, name):
    source, dest = tmp_path / "source", tmp_path / "out"
    fixture_export(source, monkeypatch)
    (source / name).write_bytes(b"bad")
    with pytest.raises(ValueError, match="manifest|checksum"):
        export.export_tokens(dest, source=source)
    assert not dest.exists()


def test_real_template_matches_every_generation_prefix_if_installed():
    if not find_spec("transformers") or not (qt.TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("Optional offline Qwen tokenizer unavailable")
    tok = qt.load_tokenizer(qt.TOKENIZER_DIR)
    tools = tools_for("clarified")
    updated, turns = qt.tokenize_dialogue(sample(), tools, tok)
    for i, turn in enumerate(turns):
        history = updated["messages"][: 2 * i + 2]
        prefix = tok.apply_chat_template(
            history, tools=tools, enable_thinking=False, add_generation_prompt=True
        )
        ids = turn["input_ids"]
        assert ids[: turn["prompt_length"]] == prefix
        assert tok.decode(prefix).count(HEADER) == 1
        target = tok.decode(ids[len(prefix) :])
        assert target.startswith("<tool_call>\n") and target.endswith("</tool_call>" + STOP)
        assert "<think>" not in target


def test_pins_match_eval_config():
    cfg = json.loads(Path("configs/qwen3-4b-ab.json").read_bytes())["settings"]
    assert (cfg["model"], cfg["revision"]) == (export.RunConfig.model, qt.REVISION)
    assert cfg["enable_thinking"] is qt.ENABLE_THINKING is False
    assert (cfg["max_tokens"], cfg["max_generation_tokens"]) == (qt.MAX_TOKENS, qt.EPISODE)
    assert cfg["max_tool_calls"] == qt.Settings.max_tool_calls
    assert f"--max-model-len {qt.CONTEXT}" in Path("scripts/serve_qwen.sh").read_text()


def test_recomputed_export_rejects_forged_local_checksums(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "out"
    fixture_export(source, monkeypatch)
    export.export_tokens(dest, source=source)
    path = dest / "tokens.jsonl"
    data = json.loads(path.read_bytes())
    data["turns"][0]["prompt_length"] -= 1
    path.write_bytes(json_line(data))
    manifest = json.loads((dest / "manifest.json").read_bytes())
    manifest["files"][path.name] = sha256(path.read_bytes()).hexdigest()
    (dest / "manifest.json").write_bytes(json_line(manifest))
    with pytest.raises(ValueError, match="mismatch in tokens.jsonl"):
        export.export_tokens(dest, source=source, check=True)


def test_broken_loss_expansion_cannot_publish(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "out"
    fixture_export(source, monkeypatch)

    def broken(turn, arm):
        example = qt.training_example(turn, arm)
        example["labels"][0] = turn["input_ids"][0]
        return example

    monkeypatch.setattr(export, "training_example", broken)
    with pytest.raises(ValueError, match="token labels"):
        export.export_tokens(dest, source=source)
    assert not dest.exists()


def test_public_report_matches_replay_and_mask_totals():
    source = json.loads(Path("docs/data/sft-corpus.json").read_bytes())
    report = json.loads(Path("docs/data/sft-tokens.json").read_bytes())
    assert report["source_manifest_sha256"] == export.SOURCE_SHA256
    assert report["tokenizer_sha256"] == qt.TOKENIZER_FILES
    assert report["libraries"] == qt.LIBRARIES
    assert report["dialogues"] == source["replayed"]
    assert report["assistant_calls"] == source["assistant_calls"]
    assert report["updated_tool_replies"] == source["assistant_calls"] - source["replayed"]
    assert report["generated_tokens_per_episode"]["max"] <= qt.EPISODE
    assert report["generated_tokens_per_call"]["max"] <= qt.MAX_TOKENS
    assert report["max_prompt_plus_allowance"] <= qt.CONTEXT
    arms = report["arms"]
    counts = source["selection"]["message_weight_sums"]["all"]
    for arm in ("full", "selective"):
        assert arms[arm]["supervised_turns"] == counts[arm]
    total = report["generated_tokens_per_episode"]["total"]
    assert arms["full"]["labeled_tokens"] == arms["weighted"]["labeled_tokens"] == total
    required = total - report["optional_tokens"]
    assert arms["selective"]["labeled_tokens"] == required
    assert arms["weighted"]["token_weight_sum"] == pytest.approx(
        required + report["optional_tokens"] * qt.OPTIONAL_ROUTE_WEIGHT
    )
