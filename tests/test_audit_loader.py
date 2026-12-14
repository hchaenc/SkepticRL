"""Comparison inputs are checked against the ledger and turn log before aggregation."""

import gzip
import json
import shutil

import pytest

from skepticrl.agents.audit import audit_run, load_audited_run
from skepticrl.agents.batch import RunConfig, evaluate_agents
from skepticrl.benchmark.store import digest, encode
from skepticrl.models.base import Completion
from skepticrl.models.mock import MockBackend


@pytest.fixture(scope="module")
def replay_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("frozen")
    original = MockBackend.generate

    def generate(self, messages, tools, **options):
        if len(messages) == 2:
            return Completion({"content": "private output"}, 100, 512, "length")
        return original(self, messages, tools, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MockBackend, "generate", generate)
        cfg = RunConfig(prompt="double_pass", traces=True)
        report = evaluate_agents(root, cfg, resamples=0)
    return root, report.parent


@pytest.fixture
def copied_run(tmp_path, replay_fixture):
    root, report = replay_fixture
    shutil.copyfile(report.parent / "config.json", tmp_path / "config.json")
    return root, shutil.copytree(report, tmp_path / "double_pass")


def _replace(directory, filename, data):
    # Even a self-consistent set of file hashes must agree with the actual replay.
    (directory / filename).write_bytes(data)
    run = json.loads((directory / "run.json").read_bytes())
    run["sha256"][filename] = digest(data)
    (directory / "run.json").write_bytes(encode(run))


def test_audited_legacy_rows_are_complete_without_private_messages(copied_run):
    root, report = copied_run
    config = report.parent / "config.json"
    settings = json.loads(config.read_bytes())
    del settings["guidance"], settings["tool_version"]
    config.write_bytes(encode(settings))
    run = json.loads((report / "run.json").read_bytes())
    run["config_sha256"] = digest(encode(settings))
    (report / "run.json").write_bytes(encode(run))
    rows = list(map(json.loads, (report / "episodes.jsonl").read_bytes().splitlines()))
    flags = [row.pop("behavior") for row in rows]
    data = b"".join(encode(row) + b"\n" for row in rows)
    _replace(report, "episodes.jsonl", data)

    result = load_audited_run(report, root)
    assert result["settings"] == settings
    assert result["config_sha256"] == run["config_sha256"]
    assert result["episodes_sha256"] == digest(data)
    assert result["prompts"] == ["double_pass"]
    assert len(result["rows"]) == 22
    assert b"private output" not in encode(result)
    for item, row, behavior in zip(result["rows"], rows, flags, strict=True):
        assert item.pop("behavior") == behavior
        actions = item.pop("actions")
        assert all(isinstance(a, str) for a in actions) and actions[0] == "format_error"
        assert item["format_errors"] == item["truncations"] == item["format_retries"] == 1
        assert item == row


@pytest.mark.parametrize(
    "field",
    [
        "cost",
        "track",
        "group_id",
        "fault",
        "format_errors",
        "truncations",
        "prompt_tokens",
        "completion_tokens",
        "success",
        "behavior",
    ],
)
def test_recomputed_row_hash_cannot_mask_invalid_metrics(copied_run, field):
    root, report = copied_run
    lines = (report / "episodes.jsonl").read_bytes().splitlines()
    first = json.loads(lines[0])
    first[field] = 123456
    lines[0] = encode(first)
    _replace(report, "episodes.jsonl", b"\n".join(lines))
    with pytest.raises(ValueError, match="diagnostics differ"):
        load_audited_run(report, root)


def test_replay_rejects_turn_usage_mismatch_and_raw_checksum_failure(copied_run):
    root, report = copied_run
    name = "traces.jsonl.gz"
    archive = report / name
    logs = gzip.decompress(archive.read_bytes()).splitlines()
    first = json.loads(logs[0])
    first["turns"][0]["completion_tokens"] -= 1
    logs[0] = encode(first)
    tampered = gzip.compress(b"\n".join(logs))
    archive.write_bytes(tampered)
    with pytest.raises(ValueError, match="checksum"):
        audit_run(report, root)
    _replace(report, name, tampered)
    with pytest.raises(ValueError, match="Model turn"):
        load_audited_run(report, root)
