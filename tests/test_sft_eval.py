"""Exercise offline skill reports without a model, a GPU or private training records."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from skepticrl.agents import adapter_probe, audit, batch, sft_eval, sft_explore, sft_service
from skepticrl.agents.study import REVISION
from skepticrl.benchmark.store import digest, encode, load_split, prepare, split_path
from skepticrl.models.mock import MockBackend
from skepticrl.training import eval_adapters, probe_reference, sft


def _args(*args):
    parser = argparse.ArgumentParser()
    sft_eval.add_sft_eval_command(parser.add_subparsers())
    return parser.parse_args(["sft-eval", *map(str, args)])


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    # Use real simulator snapshots and the real archive/replay path on a small cohort.
    prepare(tmp_path, "dev", small=True)
    fixture = load_split(tmp_path, "dev", small=True)
    split_path(tmp_path, "dev", small=False).mkdir(parents=True)

    def load(root, split, *, small):
        assert root == tmp_path and split == "dev" and not small
        return fixture

    for module in (batch, audit, sft_eval):
        monkeypatch.setattr(module, "load_split", load)
    for module in (batch, sft_eval):
        monkeypatch.setattr(module, "remaining_cases", lambda rows: rows[::-1])
    return tmp_path


def _save_arm(train, plan, arm, *, initial="a" * 64, weights=None, last=238):
    path = train / arm
    step = path / "step-000238"
    (step / "adapter").mkdir(parents=True, exist_ok=True)
    recipe = sft.settings(plan, "train", 1)
    cfg = {**recipe, "arm": arm, "initial_sha256": initial, "dtype": "bfloat16"}
    validation = [
        {"update": epoch * 119, "epoch": epoch, "val_targets_sha256": plan.target_hash}
        for epoch in (1, 2)
    ]
    summary = {
        "mode": "train",
        "arm": arm,
        "completed": True,
        "initial_sha256": initial,
        "updates": 238,
        "primary_update": 238,
        "candidate_update": 119,
        "validation": validation,
        "latest": "step-000238/adapter",
    }
    updates = [{"update": g["update"], "epoch": g["epoch"]} for g in plan.groups[:last]]
    payload = {
        "adapter/adapter_model.safetensors": weights or arm.encode(),
        "adapter/adapter_config.json": encode(
            {
                **cfg["lora"],
                "base_model_name_or_path": cfg["model"],
                "revision": cfg["revision"],
                "peft_type": "LORA",
                "bias": "none",
            }
        ),
        "progress.json": encode({"updates": updates, "validation": validation}),
    }
    for key, data in payload.items():
        (step / key).write_bytes(data)
    manifest = {
        "run_sha256": digest(encode(cfg)),
        "files": {k: digest(data) for k, data in payload.items()},
    }
    (step / "manifest.json").write_bytes(encode(manifest))
    (path / "config.json").write_bytes(encode(cfg))
    (path / "summary.json").write_bytes(encode(summary))


@pytest.fixture
def pair(tmp_path, monkeypatch):
    train = tmp_path / "train"
    plan = sft.Plan(
        list(sft.update_groups(range(1900))),
        [],
        None,
        "b" * 64,
        {"model": batch.RunConfig.model, "revision": REVISION, "alignment": {"updates": 238}},
    )
    monkeypatch.setattr(eval_adapters, "load_plan", lambda *args: plan)
    for arm in ("full", "selective"):
        _save_arm(train, plan, arm)
    return train, plan


def test_plan_pins_the_two_primary_updates_without_running_inference(pair, capsys):
    train, _ = pair
    sft_eval.sft_eval_command(_args("--plan", "--checkpoints", train))
    planned = json.loads(capsys.readouterr().out)
    configs, metadata = sft_eval.evaluation_plan(checkpoints=train)
    assert list(planned) == ["base", "full", "selective"]
    assert planned["base"]["run_id"] == "sft-base-238"
    for arm, data in metadata.items():
        cfg = configs[arm]
        assert cfg.model == planned[arm]["model"] == f"sft-{arm}-238-{data['adapter_sha256']}"
        assert cfg.client("standard", None)._verify_model
        for file, key in sft_service.FILES.items():
            payload = (train / arm / "step-000238" / "adapter" / file).read_bytes()
            assert planned[arm][key] == digest(payload)
        assert cfg.revision == REVISION and cfg.profile == "remaining"
        assert cfg.traces and not cfg.enable_thinking and cfg.seed == 42
        assert (cfg.prompt, cfg.guidance, cfg.tool_version) == (
            "standard",
            "pagination",
            "clarified",
        )
    with pytest.raises(ValueError, match="mock"):
        sft_eval.evaluation_plan("mock", train)


@pytest.mark.parametrize(
    "issue, error",
    [
        ("pilot", "recipe"),
        ("missing", "artifact"),
        ("renamed", "progress"),
        ("weights", "checksum"),
        ("partial", "completed"),
        ("duplicate", "identical"),
        ("seed", "initializations"),
        ("manifest", "manifest"),
    ],
)
def test_refuse_mixed_or_unfinished_adapters(pair, issue, error):
    train, plan = pair
    arm = train / "selective"
    step = arm / "step-000238"
    if issue == "pilot":
        p = arm / "config.json"
        p.write_bytes(encode(dict(json.loads(p.read_bytes()), mode="pilot")))
    elif issue == "missing":
        (arm / "config.json").unlink()
    elif issue == "renamed":
        _save_arm(train, plan, "selective", last=119)
    elif issue == "weights":
        (step / "adapter/adapter_model.safetensors").write_bytes(b"corrupt")
    elif issue == "partial":
        p = arm / "summary.json"
        p.write_bytes(encode(dict(json.loads(p.read_bytes()), completed=False)))
    elif issue == "seed":
        _save_arm(train, plan, "selective", initial="0" * 64)
    elif issue == "duplicate":
        _save_arm(train, plan, "selective", weights=b"full")
    else:
        (step / "manifest.json").write_bytes(
            (train / "full/step-000238/manifest.json").read_bytes()
        )
    with pytest.raises(ValueError, match=error):
        sft_eval.evaluation_plan(checkpoints=train)


def test_mock_cli_replays_and_only_publishes_aggregates(cohort, monkeypatch):
    cfg = sft_eval.evaluation_plan("mock")[0]["base"]
    directory = batch.evaluate_agents(cohort, cfg, resamples=0).parent
    monkeypatch.setattr(batch.RunConfig, "client", lambda *a: pytest.fail("unexpected inference"))
    out = cohort / "report"
    args = _args("--root", cohort, "--backend", "mock", "--out", out)
    sft_eval.sft_eval_command(args)
    raw = (out / "skills.json").read_text()
    md = (out / "skills.md").read_text()
    report = json.loads(raw)
    assert report["sources"]["models"]["base"]["traces_sha256"] == digest(
        (directory / "traces.jsonl.gz").read_bytes()
    )
    assert report["arms"]["base"]["skills"] == report["arms"]["direct"]["skills"]
    assert report["arms"]["base"]["n"] == 22
    assert "Offline mock" in md and "adaptive_plus − base" in md
    for key in (
        "task_id",
        "group_id",
        "endpoint_sha256",
        "messages",
        "evidence_handles",
        "actions",
    ):
        assert key not in raw + md
    (directory / "traces.jsonl.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        sft_eval.sft_eval_command(args)
    assert (out / "skills.json").read_text() == raw


@pytest.fixture
def service_plan(pair, tmp_path):
    cfg, adapters = sft_eval.evaluation_plan(checkpoints=pair[0])
    path = tmp_path / "plan.json"
    path.write_bytes(encode(sft_eval._plan_json(cfg, adapters)))
    return path


@pytest.fixture
def launch(service_plan, pair, tmp_path, monkeypatch):
    # Run the actual stage, checks and command builder, replacing only GPU and exec.
    def runtime():
        return {"vllm": "0.33.0", "gpu": "fixture", "torch": "2.8", "cuda": "12.8"}

    record = tmp_path / "launch.json"
    monkeypatch.setattr(sft_service, "_runtime", runtime)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sft_service.py",
            "--sft-plan",
            str(service_plan),
            "--train",
            str(pair[0]),
            "--record",
            str(record),
        ],
    )
    for k, value in sft_service.ENV.items():
        monkeypatch.setenv(k, value)
    commands = []
    monkeypatch.setattr(os, "execv", lambda python, argv: commands.append((python, argv)))
    sft_service.main()
    saved = json.loads(record.read_bytes())
    assert commands == [(sys.executable, saved["argv"])]
    return record


@pytest.fixture
def proof(pair, launch, tmp_path, monkeypatch):
    configs, _ = sft_eval.evaluation_plan(checkpoints=pair[0], launch=launch)
    scores = {"base": [-0.1], "full": [-1.1], "selective": [-2.1]}
    probes = [{"name": "test", "token_ids": [1, 2], "positions": [1], "scores": scores}]
    monkeypatch.setattr(probe_reference, "PROBES_SHA256", probe_reference._probe_hash(probes))
    runtime = dict.fromkeys(("torch", "transformers", "peft", "gpu", "cuda"), "fixture")
    ref = probe_reference._record(json.loads(launch.read_bytes())["plan"], probes, runtime)
    expected = {name: {"test": value} for name, value in scores.items()}
    report = adapter_probe._proof(
        configs, ref, adapter_probe._endpoint(batch.RunConfig.base_url), expected
    )
    path = tmp_path / "proof.json"
    path.write_bytes(encode(report))
    return path


def test_three_arms_use_paired_deltas_on_matching_cases(cohort, pair, launch, proof, monkeypatch):
    train, _ = pair
    configs, _ = sft_eval.evaluation_plan(checkpoints=train, launch=launch)
    configs = sft_eval.checked_configs(configs, proof)
    # The in-process fixture deliberately solves more tasks in Full than Selective.
    monkeypatch.setattr(
        batch.RunConfig,
        "client",
        lambda cfg, *a: MockBackend("verify" if cfg == configs["full"] else "standard"),
    )
    sft_eval.sft_eval_command(
        _args(
            "--collect",
            "--root",
            cohort,
            "--checkpoints",
            train,
            "--launch",
            launch,
            "--proof",
            proof,
            "--base-url",
            batch.RunConfig.base_url,
        )
    )
    for cfg in configs.values():
        path = batch.report_directory(cohort, cfg).parent
        assert json.loads((path / "config.json").read_bytes())["sft_launch"] == json.loads(
            launch.read_bytes()
        )
    result = sft_eval.evaluate_skills(cohort, checkpoints=train, launch=launch, proof=proof)
    assert result["sources"]["service"]["proof_sha256"] == json.loads(proof.read_bytes())["sha256"]
    assert list(result["arms"]) == [
        "base",
        "full",
        "selective",
        "direct",
        "verify",
        "adaptive_plus",
    ]
    assert (result["resamples"], result["bootstrap_seed"]) == (1000, 42)
    pairs = {(p["left"], p["right"]): p for p in result["pairs"]}
    assert pairs["base", "full"]["delta"]["pdsr"] == 1
    assert pairs["full", "selective"]["ci95"]["pdsr"] == [-1.0, -1.0]
    assert pairs["base", "selective"]["ci95"]["expected_utility"] == [0, 0]
    arms = result["arms"]
    assert pairs["full", "adaptive_plus"]["delta"]["expected_utility"] == (
        arms["adaptive_plus"]["expected_utility"] - arms["full"]["expected_utility"]
    )
    assert arms["full"]["triplet_counts"]["refusal"]["numerator"] > 0
    assert arms["full"]["skills"]["missing_records_recall"] == 1
    assert arms["base"]["format"]["episode_format_error_rate"] == 0
    md = sft_eval.skill_markdown(result)
    assert "Both adapters use update 238" in md and "selective − full" in md
    assert "McNemar p" in md and "Unfinished backup on common tasks" in md
    assert str(cohort) not in md + json.dumps(result)
    assert result["skill_pairs"][-1]["metrics"]["missing_records_recall"]["delta"] == -1
    assert (
        result["sources"]["service"]["launch_sha256"] == json.loads(launch.read_bytes())["sha256"]
    )
    assert "Backup receipt / all | Paginated backups | Unfinished / paginated" in md


def test_no_fallback_if_one_trained_run_missing_or_mislabeled(
    cohort, pair, launch, proof, monkeypatch
):
    train, _ = pair
    configs, _ = sft_eval.evaluation_plan(checkpoints=train, launch=launch)
    monkeypatch.setattr(batch.RunConfig, "client", lambda *args: MockBackend("standard"))
    configs = sft_eval.checked_configs(configs, proof)
    batch.evaluate_agents(cohort, configs["base"], resamples=0)
    args = _args("--root", cohort, "--checkpoints", train, "--launch", launch, "--proof", proof)
    with pytest.raises(ValueError, match="Missing completed AB"):
        sft_eval.sft_eval_command(args)
    wrong = replace(configs["full"], model=configs["selective"].model)
    batch.evaluate_agents(cohort, wrong, resamples=0)
    with pytest.raises(ValueError, match="model"):
        sft_eval.sft_eval_command(args)
    assert not (cohort / "comparisons").exists()


def test_replayed_dev_baseline_matches_all_previously_published_numbers():
    data = Path(__file__).resolve().parents[1] / "docs" / "data"
    old = json.loads((data / "matched-remaining.json").read_bytes())
    report = json.loads((data / "sft-dev-baseline.json").read_bytes())
    assert report["profile"] == "remaining" and report["backend"] == "vllm"
    assert set(report["sources"]["models"]) == {"base"}
    for field in ("dev_sha256", "selection_sha256"):
        assert report["sources"][field] == old["sources"][field]
    source = report["sources"]["models"]["base"]
    assert all(source[k] == v for k, v in old["sources"]["AB"].items())
    assert source["revision"] == REVISION
    assert set(report["arms"]) == {"base", "direct", "verify", "adaptive_plus"}
    for label, metrics in report["arms"].items():
        previous = old["arms"]["AB" if label == "base" else label]
        assert all(metrics[k] == v for k, v in previous.items())
        if label != "base":
            pair = next(p for p in report["pairs"] if p["right"] == label)
            prior = next(p for p in old["pairs"] if p["left"] == label)
            assert pair["left"] == "base"
            for key, bounds in pair["ci95"].items():
                assert bounds == [-x for x in reversed(prior["ci95"][key])]
                assert pair["delta"][key] == -prior["delta"][key]
    skills = report["arms"]["base"]["skills"]["counts"]
    assert skills["cursor_error_rate"] == {"numerator": 32, "denominator": 800}
    assert skills["eligible_cursor_error_rate"] == {"numerator": 31, "denominator": 616}
    assert skills["unfinished_replica_rate"] == {"numerator": 33, "denominator": 101}
    assert skills["conflict_recovery_rate"] == {"numerator": 0, "denominator": 26}
    assert skills["stale_sources_recall"] == {"numerator": 0, "denominator": 65}
    verify = report["arms"]["verify"]["skills"]
    assert verify["stale_sources_recall"] == 1 and verify["stale_sources_proof_rate"] == 0


def test_launch_binds_all_three_models_to_private_staged_files(pair, launch, monkeypatch):
    saved = json.loads(launch.read_bytes())
    train, _ = pair
    cfgs, _ = sft_eval.evaluation_plan(checkpoints=train, launch=launch)
    aliases = [cfg.model for cfg in cfgs.values()]
    assert len(set(aliases)) == 3
    assert all(saved["launch_id"] in name for name in aliases)
    assert cfgs["base"].run_id != "qwen-2e-ab"
    assert all(cfg.client("standard", None)._verify_model for cfg in cfgs.values())
    cmd = saved["argv"]
    assert cmd[cmd.index("--served-model-name") + 1] == aliases[0]
    assert cmd[cmd.index("--revision") + 1] == REVISION
    assert cmd[cmd.index("--max-loras") + 1] == "2"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
    assert cmd[cmd.index("--lora-dtype") + 1] == "bfloat16"
    assert "--enable-lora" in cmd
    for arm in ("full", "selective"):
        folder = Path(saved["adapter_root"]) / arm
        assert f"{cfgs[arm].model}={folder}" in cmd
        for name, key in sft_service.FILES.items():
            assert digest((folder / name).read_bytes()) == saved["plan"][arm][key]
    original = train / "full/step-000238/adapter/adapter_model.safetensors"
    original.write_bytes(b"replaced")
    assert (Path(saved["adapter_root"]) / "full/adapter_model.safetensors").read_bytes() == b"full"
    with pytest.raises(SystemExit):
        sft_service.main()  # refuse to overwrite the old service record
    assert json.loads(launch.read_bytes()) == saved


@pytest.mark.parametrize("damage", ["swapped", "pilot", "config", "symlink", "rank", "alias"])
def test_server_rejects_wrong_files_before_gpu_setup(
    service_plan, pair, tmp_path, monkeypatch, damage
):
    train = pair[0]
    entry = train / "selective/step-000238/adapter"
    weights = entry / "adapter_model.safetensors"
    plan = json.loads(service_plan.read_bytes())
    if damage in ("swapped", "pilot"):
        weights.write_bytes(b"full" if damage == "swapped" else b"pilot")
    elif damage == "config":
        (entry / "adapter_config.json").write_bytes(b"{}")
    elif damage == "symlink":
        weights.rename(entry / "actual")
        weights.symlink_to(entry / "actual")
    elif damage == "rank":
        config_path = entry / "adapter_config.json"
        cfg = json.loads(config_path.read_bytes())
        cfg["r"] = 64
        config_path.write_bytes(encode(cfg))
        plan["selective"]["adapter_config_sha256"] = digest(config_path.read_bytes())
        sha = digest(
            encode({f"adapter/{f}": plan["selective"][k] for f, k in sft_service.FILES.items()})
        )
        plan["selective"].update(
            model="sft-selective-238-" + sha,
            run_id="sft-selective-238-" + sha[:16],
            adapter_sha256=sha,
        )
    else:
        plan["selective"]["model"] = plan["full"]["model"]
    service_plan.write_bytes(encode(plan))
    record = tmp_path / "bad.json"
    monkeypatch.setattr(sft_service, "_runtime", lambda: pytest.fail("touched GPU"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sft_service.py",
            "--sft-plan",
            str(service_plan),
            "--train",
            str(train),
            "--record",
            str(record),
        ],
    )
    with pytest.raises(SystemExit):
        sft_service.main()
    assert not record.exists() and not list(tmp_path.glob("adapters-*"))


def test_shell_dry_run_has_no_gpu_or_filesystem_side_effects(service_plan, pair, tmp_path):
    record = tmp_path / "dry.json"
    result = subprocess.run(
        [
            "bash",
            "scripts/serve_qwen.sh",
            "--sft-plan",
            str(service_plan),
            "--train",
            str(pair[0]),
            "--record",
            str(record),
            "--dry-run",
        ],
        env={
            **os.environ,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        },
        check=True,
        text=True,
        capture_output=True,
    )
    args = shlex.split(result.stdout)
    assert args[1:5] == ["-m", "vllm.entrypoints.cli.main", "serve", "Qwen/Qwen3-4B"]
    assert "--enable-lora" in args and len(args[args.index("--lora-modules") + 1 :]) == 2
    assert not record.exists() and not list(tmp_path.glob("adapters-*"))


@pytest.mark.parametrize("field", ["argv", "plan", "sha256", "runtime"])
def test_modified_service_metadata_fails_before_replay(launch, pair, field):
    record = json.loads(launch.read_bytes())
    if field == "argv":
        record["argv"][-1] = record["argv"][-2]
        record["sha256"] = digest(encode({k: v for k, v in record.items() if k != "sha256"}))
    elif field == "runtime":
        record["runtime"]["vllm"] = "other"
    elif field == "plan":
        record["plan"]["base"]["revision"] = "main"
    else:
        record[field] = "0" * 64
    launch.write_bytes(encode(record))
    with pytest.raises(ValueError):
        sft_eval.evaluation_plan(checkpoints=pair[0], launch=launch)


def test_old_base_and_missing_metadata_cannot_be_used_for_paired_results(
    pair, cohort, launch, proof, monkeypatch
):
    monkeypatch.setattr(batch.RunConfig, "client", lambda *a: MockBackend("standard"))
    base = sft_eval.evaluation_plan()[0]["base"]
    batch.evaluate_agents(cohort, base, resamples=0)
    with pytest.raises(ValueError, match="needs --launch"):
        sft_eval.evaluate_skills(cohort, checkpoints=pair[0])
    with pytest.raises(ValueError, match="Missing completed AB"):
        sft_eval.evaluate_skills(cohort, checkpoints=pair[0], launch=launch, proof=proof)
    with pytest.raises(ValueError, match="--base-url"):
        sft_eval.sft_eval_command(_args("--collect", "--checkpoints", pair[0], "--launch", launch))
    with pytest.raises(ValueError, match="--checkpoints"):
        sft_eval.evaluation_plan(launch=launch)


def test_exploration_reuses_verified_launch_and_seeds_across_arms(
    pair, launch, proof, tmp_path, monkeypatch
):

    parser = argparse.ArgumentParser()
    sft_explore.add_explore_command(parser.add_subparsers())
    out = tmp_path / "sampling"
    options = [
        "sft-explore",
        "--backend",
        "vllm",
        "--checkpoints",
        str(pair[0]),
        "--launch",
        str(launch),
        "--proof",
        str(proof),
        "--root",
        str(tmp_path),
        "--out",
        str(out),
    ]
    configs, _ = sft_eval.evaluation_plan(checkpoints=pair[0], launch=launch)
    models = [configs[arm].model for arm in ("full", "selective")]
    seeds = {model: [] for model in models}
    checks = []
    scripted = MockBackend("standard")

    def request(self, method, path, payload=None):
        if method == "GET":
            assert path == "/models"
            checks.append(self.model)
            return 200, encode({"data": [{"id": model} for model in models]})
        assert method == "POST" and path == "/chat/completions"
        data = json.loads(payload)
        assert data["model"] == self.model
        assert data["temperature"] == 0.7 and data["top_p"] == 1.0
        assert data["chat_template_kwargs"] == {"enable_thinking": False}
        assert 0 < data["max_tokens"] <= 512
        if len(data["messages"]) == 2:
            seeds[self.model].append(data["seed"])
        else:
            assert data["seed"] == seeds[self.model][-1]
        reply = scripted.generate(
            data["messages"], data["tools"], max_tokens=data["max_tokens"], seed=data["seed"]
        )
        return 200, encode(
            {
                "model": self.model,
                "choices": [{"message": reply.message, "finish_reason": reply.finish_reason}],
                "usage": {
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                },
            }
        )

    monkeypatch.setattr(batch.VLLMBackend, "_request", request)
    with pytest.raises(ValueError, match="endpoint"):
        sft_explore.explore_command(
            parser.parse_args([*options, "--base-url", "http://127.0.0.1:8001/v1", "--collect"])
        )
    assert not checks
    online = [*options, "--base-url", batch.RunConfig.base_url, "--workers", "1", "--collect"]
    sft_explore.explore_command(parser.parse_args(online))
    assert checks == models
    schedule = seeds[models[0]]
    assert schedule == seeds[models[1]] and len(schedule) == 176
    assert all(len(set(schedule[i : i + 8])) == 8 for i in range(0, 176, 8))
    raw = (out / "exploration.json").read_bytes()
    result = json.loads(raw)
    assert list(result["arms"]) == ["full", "selective"]
    assert str(tmp_path).encode() not in raw and b"127.0.0.1" not in raw
    for arm, report in result["arms"].items():
        assert report["source"]["launch_sha256"] == json.loads(launch.read_bytes())["sha256"]
        assert report["source"]["model"] == configs[arm].model
        assert report["status"] == "diagnostic_only" and report["minimum_met"] is None
    monkeypatch.setattr(batch.VLLMBackend, "_request", lambda *a: pytest.fail("unexpected request"))
    sft_explore.explore_command(parser.parse_args(options))
    assert (out / "exploration.json").read_bytes() == raw
    with pytest.raises(ValueError, match="settings changed"):
        sft_explore.explore_command(parser.parse_args([*online, "--workers", "2"]))
    saved = json.loads(launch.read_bytes())
    saved["sha256"] = "0" * 64
    launch.write_bytes(encode(saved))
    with pytest.raises(ValueError):
        sft_explore.explore_command(parser.parse_args(online))


def test_proof_mandatory_before_both_real_collections(pair, launch, tmp_path, monkeypatch):
    monkeypatch.setattr(batch.RunConfig, "client", lambda *a, **kw: pytest.fail("contacted server"))
    args = [
        "--root",
        str(tmp_path),
        "--checkpoints",
        str(pair[0]),
        "--launch",
        str(launch),
        "--base-url",
        batch.RunConfig.base_url,
        "--collect",
    ]
    with pytest.raises(ValueError, match="--proof"):
        sft_eval.sft_eval_command(_args(*args))
    parser = argparse.ArgumentParser()
    sft_explore.add_explore_command(parser.add_subparsers())
    with pytest.raises(ValueError, match="--proof"):
        sft_explore.explore_command(parser.parse_args(["sft-explore", "--backend", "vllm", *args]))
    assert not (tmp_path / "exploration").exists()


def test_study_compares_three_cells_and_replays_offline(pair, launch, proof, tmp_path, monkeypatch):
    from collections import Counter

    parser = argparse.ArgumentParser()
    sft_explore.add_explore_command(parser.add_subparsers())
    out = tmp_path / "measure"
    args = [
        "sft-explore",
        "--backend",
        "vllm",
        "--root",
        str(tmp_path),
        "--checkpoints",
        str(pair[0]),
        "--launch",
        str(launch),
        "--proof",
        str(proof),
        "--smoke-study",
        "--out",
        str(out),
        "--hourly-usd",
        "2.0",
    ]
    configs, _ = sft_eval.evaluation_plan(checkpoints=pair[0], launch=launch)
    starts = []
    backend = MockBackend("standard")

    def request(self, method, path, payload=None):
        if method == "GET":
            return 200, encode({"data": [{"id": self.model}]})
        body = json.loads(payload)
        if len(body["messages"]) == 2:
            starts.append((self.model, body["temperature"], body["seed"]))
        reply = backend.generate(
            body["messages"], body["tools"], max_tokens=body["max_tokens"], seed=body["seed"]
        )
        return 200, encode(
            {
                "model": self.model,
                "choices": [{"message": reply.message, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        )

    monkeypatch.setattr(batch.VLLMBackend, "_request", request)
    sft_explore.explore_command(
        parser.parse_args([*args, "--collect", "--base-url", batch.RunConfig.base_url])
    )
    study = out / "smoke-study.json"
    raw = study.read_bytes()
    compare = json.loads(raw)
    assert len(starts) == 1584
    assert len(compare["cells"]) == 3
    for arm, cfg in configs.items():
        cool = Counter(seed for alias, temp, seed in starts if alias == cfg.model and temp == 0.7)
        warm = Counter(seed for alias, temp, seed in starts if alias == cfg.model and temp == 1.0)
        assert cool == warm + warm and warm.total() == 176
        for section in compare["cells"].values():
            m = section[arm]
            assert m["attempts"] > 0 and m["failed_attempts"] == m["timeout_attempts"] == 0
            assert m["gpu_sampled_peak_mib"] is None
            assert m["episodes_per_hour"] > 0
            assert compare["contrasts"][arm]["temperature_1_minus_0.7"]["mixed_rate"] == 0
    assert compare["status"] == "diagnostic_only"
    for projection in compare["matched_projection"].values():
        assert projection["usd"] == 2 * projection["hours"] > 0
    monkeypatch.setattr(batch.VLLMBackend, "_request", lambda *a, **kw: pytest.fail("new request"))
    sft_explore.explore_command(parser.parse_args(args))
    assert study.read_bytes() == raw
    path = next((tmp_path / "exploration" / "vllm" / "smoke").glob("*/complete.json"))
    saved = json.loads(path.read_bytes())
    saved["timing"]["elapsed"] *= 0.5
    path.write_bytes(encode(saved) + b"\n")
    with pytest.raises(ValueError, match="matrix changed"):
        sft_explore.explore_command(parser.parse_args(args))


def test_matched_report_reuses_base_subset_and_both_complete_arms(
    cohort, pair, launch, proof, monkeypatch
):
    parser = argparse.ArgumentParser()
    sft_explore.add_explore_command(parser.add_subparsers())
    opts = [
        "sft-explore",
        "--backend",
        "vllm",
        "--profile",
        "remaining",
        "--root",
        str(cohort),
        "--checkpoints",
        str(pair[0]),
        "--launch",
        str(launch),
        "--proof",
        str(proof),
    ]
    collect = ["--collect", "--base-url", batch.RunConfig.base_url]
    monkeypatch.setattr(sft_explore, "load_split", batch.load_split)
    clients = []

    def client(cfg, *args, **kwargs):
        clients.append(cfg)
        return MockBackend("standard")

    monkeypatch.setattr(batch.RunConfig, "client", client)
    for name in ("base-deployment", "both"):
        sft_explore.explore_command(parser.parse_args([*opts, *collect, "--arm", name]))
    assert len(clients) == 3 and all(c.workers == 4 for c in clients)

    def fail(*args, **kwargs):
        pytest.fail("Requested another rollout")

    monkeypatch.setattr(batch.RunConfig, "client", fail)
    out = cohort / "joined"
    joined = [*opts, "--arm", "matched", "--out", str(out)]
    sft_explore.explore_command(parser.parse_args([*joined, *collect]))
    raw = (out / "exploration.json").read_bytes()
    report = json.loads(raw)
    assert report["design"]["tasks_per_arm"] == {"base": 10, "full": 22, "selective": 22}
    assert report["arms"]["base"]["tracks"]["paired"]["n_tasks"] == 0
    assert report["arms"]["base"]["status"] == "diagnostic_only"
    assert report["arms"]["full"]["status"] == "blocked"
    assert (
        report["arms"]["base"]["source"]["seed_schedule_sha256"]
        == report["design"]["deployment_seeds_sha256"]
    )
    md = (out / "exploration.md").read_text()
    assert "| Event | base | full | selective |" in md and "| Event | full | selective |" in md
    sft_explore.explore_command(parser.parse_args(joined))
    assert (out / "exploration.json").read_bytes() == raw


def test_risk_plan_uses_the_same_three_verified_aliases(pair, launch, proof, tmp_path, monkeypatch):
    from skepticrl.agents import risk_study

    parser = argparse.ArgumentParser()
    risk_study.add_risk_command(parser.add_subparsers())
    args = parser.parse_args(
        [
            "sft-risk",
            "--backend",
            "vllm",
            "--checkpoints",
            str(pair[0]),
            "--launch",
            str(launch),
            "--proof",
            str(proof),
            "--base-url",
            batch.RunConfig.base_url,
            "--collect",
            "--root",
            str(tmp_path),
        ]
    )
    monkeypatch.setattr(batch.RunConfig, "client", lambda *a: pytest.fail("Unexpected inference"))
    design, configs = risk_study._design(args)
    assert set(configs) == {"base", "full", "selective"}
    assert design["launch_sha256"] == json.loads(launch.read_bytes())["sha256"]
    assert design["proof_sha256"] == json.loads(proof.read_bytes())["sha256"]
    assert design["model_alias_sha256"] == {
        arm: digest(cfg.model.encode()) for arm, cfg in configs.items()
    }
    args.base_url = "http://127.0.0.1:8889/v1"
    with pytest.raises(ValueError, match="endpoint"):
        risk_study.risk_command(args)
    assert not (tmp_path / "risk-v1").exists()
