"""Rehearse both optimizer schedules with an isolated tiny controller. No Dev or Hub."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from skepticrl.training import grpo_pilot as spec

ROOT = Path(__file__).resolve().parents[1]


def test_short_plan_cli_matches_public_freeze():
    out = subprocess.run(
        [sys.executable, "-B", "scripts/run_grpo.py", "--mode", "short-plan"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"},
        check=True,
        text=True,
        capture_output=True,
    )
    plans = json.loads(out.stdout)
    assert plans == json.loads((ROOT / "docs/data/grpo-short-plan.json").read_bytes())
    pilot = spec.plan("pilot")
    for arm in ("a", "b"):
        plan = plans[arm]
        assert plan == spec.plan("short", arm=arm)
        for key in (
            "seed",
            "initial_full_tensors",
            "optimizer",
            "sampling",
            "task_divisor",
            "beta",
            "learning_rate",
            "epsilon",
            "schedule",
            "max_grad_norm",
            "advantage",
        ):
            assert plan[key] == pilot[key]
        assert plan["windows"] == [16] * 3 and plan["rollouts"] == 384
        assert not plan["control_indices"] and not plan["control_sha256"]
        assert "check_after_update" not in plan["monitor"]
        assert plan["monitor"]["continuous"]["diagnostic_only"] is False
        assert plan["monitor"]["each_step"]["baseline"] == "before"
        assert plan["rollout_seed_rule"] == "fixed_task_slot_turn_v1"
    with pytest.raises(ValueError):
        spec.plan("short")
    with pytest.raises(ValueError):
        spec.plan("short", arm="a", legacy=True)


def test_train_only_profiles_are_disjoint_and_no_weights_needed():
    out = subprocess.run(
        [sys.executable, "-B", "scripts/run_grpo.py", "--mode", "plan"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"},
        check=True,
        text=True,
        capture_output=True,
    )
    plans = json.loads(out.stdout)
    smoke, pilot = plans["smoke"], plans["pilot"]
    assert smoke == spec.plan("smoke") and pilot == spec.plan("pilot")
    assert smoke["windows"] == [8, 8] and smoke["rollouts"] == 128
    assert pilot["windows"] == [8] * 6 + [2] and pilot["rollouts"] == 400
    assert smoke["indices"] + pilot["indices"] + pilot["control_indices"] == list(range(90))
    assert not smoke["control_indices"] and smoke["monitor"] is None
    assert pilot["monitor"]["panel"]["pairs"] == 64
    # The pre-4B.0 task/seed order is unchanged.
    assert (
        smoke["cases_sha256"] == "b4f62f01dc7f6971069f872b60cf51216781cde70c3c87af55833966aa5c15e0"
    )
    assert (
        pilot["cases_sha256"] == "c44d8ea15682ef63eb742641a6cbd6c4e23581c70752b522c907f1c51aad0c3d"
    )
    assert (
        pilot["control_sha256"]
        == "abc40a7df4e6f8ff1b2f49b00a6a489d951350a3f6ac1ddd15c33c468b29889d"
    )
    frozen = json.loads((ROOT / "docs/data/grpo-pilot-plan.json").read_bytes())
    assert plans == frozen
    previous = json.loads((ROOT / "docs/data/grpo-pilot-plan-v1.json").read_bytes())
    assert previous == {"smoke": smoke, "pilot": spec.plan("pilot", legacy=True)}
    assert pilot["monitor"]["continuous"]["pairs"] == 32
    assert pilot["monitor"]["hold_on_drop_at_least"]["check_gap"] == 4
    assert pilot["monitor"]["hold_on_rise_at_least"]["low_checks"] == 4
    for p in plans.values():
        assert p["task_divisor"] == 4096 * 8 and p["start_update"] == 238
        assert p["sampling"]["temperature"] == 0.7 and p["sampling"]["top_p"] == 1.0


@pytest.mark.parametrize(
    "args",
    [
        ["--mode", "short", "--out", "a", "--smoke", "old"],
        ["--mode", "short", "--arm", "a", "--out", "a"],
        ["--mode", "pilot", "--arm", "b", "--out", "b", "--smoke", "old"],
        ["--mode", "short-plan", "--out", "plan"],
        ["--mode", "paired-plan", "--smoke", "old"],
        ["--mode", "paired-plan", "--out", "plan"],
        ["--mode", "short-audit", "--runs", "a", "b"],
        ["--mode", "short-audit", "--smoke", "old"],
        ["--mode", "short-audit", "--smoke", "old", "--runs", "a", "b", "--out", "new"],
        ["--mode", "short-compare", "--runs", "a", "b"],
        ["--mode", "short-compare", "--smoke", "old"],
        ["--mode", "short-compare", "--smoke", "old", "--runs", "a", "b", "--out", "new"],
        ["--mode", "pilot", "--out", "pilot"],
        ["--mode", "smoke", "--out", "smoke", "--smoke", "old"],
        ["--mode", "check", "--out", "missing"],
        ["--mode", "smoke"],
    ],
)
def test_invalid_invocations_never_need_trl(tmp_path, args):
    out = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/run_grpo.py"), *args],
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "HF_HUB_OFFLINE": "1"},
        text=True,
        capture_output=True,
    )
    assert out.returncode == 2 and "No module named" not in out.stderr
    assert not list(tmp_path.iterdir())


def test_tied_or_missing_window_cannot_launch_pilot():
    row = {"adapter_changed": True, "grad_norm": 0.001}
    record = {"mode": "smoke", "steps": [row]}
    assert not spec.smoke_ready(record)
    record["steps"].append(dict(row))
    assert spec.smoke_ready(record)
    record["steps"][0]["grad_norm"] = 0
    assert not spec.smoke_ready(record)


def test_control_changes_paired_and_reordering_rejected():
    rows = [
        {
            "rl_index": i,
            "risk": 0.01 if i % 2 else 0.80,
            "fault": "clean",
            "checked": True,
            "success": True,
            "reward": 0.8,
            "cost": 3,
            "abstained": False,
            "outcome": "correct_answer",
            "format_errors": 0,
        }
        for i in spec.CONTROLS
    ]
    changed = deepcopy(rows)
    changed[0].update(success=False, reward=-1, outcome="wrong_answer")
    results = spec.paired_controls({"before": rows, "after": changed})
    assert results["regressed"] == 1 and results["fixed"] == 0
    assert results["reward_delta"] == pytest.approx(-1.8 / 24)
    with pytest.raises(ValueError, match="diagnostic tasks"):
        spec.paired_controls({"before": rows, "after": changed[::-1]})


def test_cpu_two_stage_training_and_verification(tmp_path, monkeypatch):
    pytest.importorskip("trl", minversion="1.20.0")
    # Reuse the tiny controller offline with its parity-based rule actions.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_grpo_step import _Probe, tiny_policy

    from skepticrl.agents import risk_pairs
    from skepticrl.models.mock import MockBackend
    from skepticrl.training import grpo_gpu as gpu
    from skepticrl.training import grpo_panel as panel
    from skepticrl.training import grpo_preflight as gate

    # The toy tokenizer has no Qwen chat template. Exercise the real monitor with
    # deterministic teacher token debits, as in the panel tests.
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([1] * 124, 101))
    monkeypatch.setattr(
        panel, "PROMPTS_SHA256", "ce930373ac784b98d212f7c524cc66b9643041805270b58bdcc027f2c54e3301"
    )

    def collect(model, tokenizer):
        assert model.active_adapters == ["default"]
        return [
            {
                "case_id": k["case_id"],
                "kind": k["kind"],
                "scores": dict.fromkeys(gpu.continuous.TOOLS, -2.0),
            }
            for k in panel.panel_keys()[:64]
        ]

    monkeypatch.setattr(gpu.continuous, "collect", collect)
    model, tok, _ = tiny_policy()
    with pytest.raises(ValueError, match="policy adapter"):
        gpu._measure(type("Ref", (), {"active_adapters": ["ref"]})(), tok, {}, "mid", tmp_path)
    monkeypatch.setattr(spec, "FULL_TENSORS", gpu.weights(model))
    monkeypatch.setattr(gate, "validate_preflight", lambda report: None)
    monkeypatch.setattr(
        gpu,
        "load_verified_full",
        lambda bundle: (deepcopy(model), tok, {"candidate_runtime": {"gpu": "tiny-test"}}),
    )
    monkeypatch.setattr(gpu, "GreedyControl", lambda *args: MockBackend("verify"))
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(gpu.torch.cuda, name, lambda: 0)

    def controller(trainer, model, index):
        if not hasattr(trainer, "snapshots"):
            trainer.snapshots = []
        trainer.window = []
        return _Probe.sample_group(trainer, model, index)

    monkeypatch.setattr(gpu.PilotTrainer, "sample_group", controller)
    smoke, pilot = tmp_path / "smoke", tmp_path / "pilot"
    with pytest.raises(ValueError, match="Unsealed"):
        gpu.run("pilot", tmp_path, pilot, smoke)
    assert not pilot.exists()
    result = gpu.run("smoke", tmp_path, smoke, None)
    assert spec.smoke_ready(result)
    assert spec.check(smoke) == result
    for s in result["steps"]:
        assert s["grad_norm"] > 0 and s["adapter_changed"]
        assert s["reference_sha256"] == spec.FULL_TENSORS
        assert s["drift_rmse"] < 1e-5
    assert result["steps"][0]["sampled_kl"] == 0
    with pytest.raises(ValueError, match="fresh output"):
        gpu.run("smoke", tmp_path, smoke, None)
    result = gpu.run("pilot", tmp_path, pilot, smoke)
    assert result["groups"][0]["policy_sha256"] == spec.FULL_TENSORS
    assert result["groups"][0]["policy_sha256"] != spec.check(smoke)["reloaded_sha256"]
    assert len(result["steps"]) == 7 and result["steps"][-1]["groups"] == 2
    assert result["paired"]["before"]["n"] == 24
    assert result["paired"]["reward_delta"] == 0
    assert result["monitor"]["decision"] == "REVIEW"
    assert len(result["monitor"]["continuous"]) == 9
    broken = deepcopy(result)
    broken["continuous"]["step_2"]["policy_sha256"] = "stale"
    with pytest.raises(ValueError, match="Wrong policy for continuous"):
        spec.check_steps(broken)
    broken = deepcopy(result)
    broken["continuous"]["step_2"]["rows"][0]["scores"]["compute"] = -3.0
    with pytest.raises(ValueError, match="Monitor summary mismatch"):
        spec.check_steps(broken)
    del broken["continuous"]["step_2"]
    with pytest.raises(ValueError, match="Wrong continuous phases"):
        spec.check_steps(broken)
    assert result["monitor"]["counts"]["after"]["valid_refusals"] == 16
    assert "REVIEW" in spec.render(result)
    bad = deepcopy(result)
    bad["monitor"]["decision"] = "HOLD"
    with pytest.raises(ValueError, match="Monitor summary"):
        spec.check_steps(bad)
    bad = deepcopy(result)
    bad["panels"]["after"]["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete behavior monitor"):
        spec.check_steps(bad)
    assert spec.check(pilot, smoke=smoke) == result

    # Original v1 archives have no per-update scores. Keep their own checks
    # and reject a stale or partially rewritten plan under either version.
    legacy = deepcopy(result)
    legacy["plan"] = spec.plan("pilot", legacy=True)
    with pytest.raises(ValueError, match="Unexpected continuous"):
        spec.check_steps(legacy)
    del legacy["continuous"]
    del legacy["monitor"]["continuous"]
    spec.check_steps(legacy)
    legacy["plan"]["monitor"]["hold_on_drop_at_least"]["high_checks"] = 5
    with pytest.raises(ValueError, match="Training plan mismatch"):
        spec.check_steps(legacy)
    with pytest.raises(ValueError, match="prerequisite"):
        spec.check(pilot)
    bad = deepcopy(result)
    bad["groups"][-1]["policy_sha256"] = spec.FULL_TENSORS
    with pytest.raises(ValueError, match="stale"):
        spec.check_steps(bad)
    bad = deepcopy(result)
    bad["steps"][1]["scored_tokens"] += 1
    with pytest.raises(ValueError, match="token diagnostics"):
        spec.check_steps(bad)
    bad = deepcopy(result)
    bad["steps"][1]["reference_sha256"] = "corrupt"
    with pytest.raises(ValueError, match="Reference moved"):
        spec.check_steps(bad)

    # Force a behavioral regression only at the midpoint. A later recovery on
    # reload must not erase the hold, or manufacture a full 50-task completion.
    def regress(backend, tokenizer, phase):
        rows = panel.collect_panel(backend, tokenizer, phase)
        if phase == "mid":
            for row in rows[1:8:2]:
                row.update(checked=False, outcome="compute")
        return rows

    monkeypatch.setattr(gpu, "collect_panel", regress)
    held = tmp_path / "held"
    stopped = gpu.run("pilot", tmp_path, held, smoke)
    assert len(stopped["steps"]) == 4 and len(stopped["groups"]) == 32
    assert stopped["monitor"]["reasons"] == {"mid": ["high_checks", "check_gap"], "after": []}
    assert len(stopped["monitor"]["continuous"]) == 6
    assert "HOLD" in spec.render(stopped)
    assert spec.check(held, smoke=smoke) == stopped
    bad = deepcopy(stopped)
    bad["panels"]["mid"]["rows"] = bad["panels"]["before"]["rows"]
    with pytest.raises(ValueError, match="midpoint"):
        spec.check_steps(bad)
    (smoke / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        spec.check(pilot, smoke=smoke)


def test_real_tokenizer_and_greedy_kv_control():
    pytest.importorskip("trl", minversion="1.20.0")
    from skepticrl.training.qwen_tokens import TOKENIZER_DIR

    if not (TOKENIZER_DIR / "tokenizer.json").exists():
        pytest.skip("Requires the pinned tokenizer")
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from skepticrl.training.grpo_adapter import training_tokenizer
    from skepticrl.training.grpo_gpu import GreedyControl

    tok = training_tokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tok),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        ).eval()
        backend = GreedyControl(model, tok)
        msg = [{"role": "user", "content": "toy test"}]
        a = backend.generate(msg, [], max_tokens=2, seed=1)
        b = backend.generate(msg, [], max_tokens=2, seed=42)
        assert a == b and 1 <= a.completion_tokens <= 2
