"""Compare TRL accumulation to an independent, one-shot paired objective on a tiny LoRA."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import pytest

from skepticrl import make, run_policy
from skepticrl.scenario import Settings, sample_fault
from skepticrl.training.grpo_loss import logprobs
from skepticrl.training.grpo_rollout import Episode, Request, Sample, Turn, _row
from skepticrl.training.sampling import plan_cases

INDICES = range(50_100, 50_116)  # Separate CPU fixtures, covering 1% through 80%.


def _fixture_pair(index, all_tied):
    options = plan_cases("rl", 1, offset=index)[0].options
    fault = sample_fault(replace(Settings(**options), failure_rate=1.0))
    groups = []
    for branch, hidden in enumerate(("clean", fault)):
        # Some tasks tie in only one branch. The final task ties in both.
        tied = all_tied or index % 4 in (branch, 3)
        rows, turns = [], []
        for slot in range(4):
            env = make(**(options | {"fault": hidden}))
            public = env.reset()
            route = "direct" if tied or slot % 2 == 0 else "verify"
            result = {"final": run_policy(env, route), "format_errors": 0, "truncations": 0}
            rows.append(_row(env, public, result))
            # Synthetic sampled scores exercise clipping and unequal response lengths.
            i = 4 * branch + slot
            ids = (21 + i, 2) if slot % 2 else (6 + i,)
            turns.append(Turn(Request((17, 9), len(ids), i), Sample(ids, (-4.2,) * len(ids))))
        mean = fmean(r["reward"] for r in rows)
        groups.append(
            tuple(Episode((t,), r, r["reward"] - mean) for t, r in zip(turns, rows, strict=True))
        )
    return tuple(groups)


def _objective(model, reference, pairs):
    # This oracle uses neither turn_loss nor the trainer's weights, divisors or tie logic.
    terms = []
    for index, groups in pairs.items():
        p = Settings(**plan_cases("rl", 1, offset=index)[0].options).risk
        for weight, group in zip((1 - p, p), groups, strict=True):
            if len({e.row["reward"] for e in group}) == 1:
                continue
            for episode in group:
                for turn in episode.turns:
                    current = logprobs(model, turn.request, turn.sample)
                    delta = logprobs(reference, turn.request, turn.sample) - current
                    ratio = (current - current.new_tensor(turn.sample.logprobs)).exp()
                    pg = ratio * episode.advantage
                    clipped = ratio.clamp(0.8, 1.2) * episode.advantage
                    kl = delta.expm1() - delta
                    terms.append(weight * (-pg.minimum(clipped) + 0.02 * kl).sum())
    return sum(terms) / (16 * 4 * 4096)


@pytest.mark.parametrize("all_tied", [False, True])
def test_paired_window_gradient_and_tied_branches(tmp_path, monkeypatch, all_tied):
    pytest.importorskip("trl", minversion="1.20.0")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import torch
    from check_grpo_step import _params, tiny_policy
    from datasets import Dataset

    from skepticrl.training.grpo_trainer import OrdersGRPOTrainer, orders_config

    model, tok, _ = tiny_policy()
    reference = deepcopy(model).eval().requires_grad_(False)
    args = orders_config(
        gradient_accumulation_steps=16,
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        fp16=False,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
        activation_checkpointing=False,
        max_steps=1,
        learning_rate=2e-6,
        beta=0.02,
        shuffle_dataset=False,
    )
    trainer = OrdersGRPOTrainer(
        model=model,
        processing_class=tok,
        args=args,
        train_dataset=Dataset.from_dict({"rl_index": list(INDICES)}),
    )
    trainer.paired = True
    trainer.current_gradient_accumulation_steps = 16
    # Simulate a later window. KL is nonzero even for episodes in a tied branch.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B.default." in name:
                param.mul_(20)
    pairs = {i: _fixture_pair(i, all_tied) for i in INDICES}
    monkeypatch.setattr(trainer, "sample_group", lambda model, index: pairs[index])
    losses = [trainer.training_step(model, [{"rl_index": i}] * 8) for i in INDICES]
    assert len(trainer.step_reports) == 1
    assert torch.equal(_params(model, "ref"), _params(reference, "default"))
    assert all(p.grad is None for n, p in model.named_parameters() if ".ref." in n)
    params = [p for p in model.parameters() if p.requires_grad]
    if all_tied:
        assert all(p.grad is None or not p.grad.any() for p in params)
        assert all(loss.item() == 0 for loss in losses)
        assert trainer.step_reports[0]["loss"] == 0
        return

    expected = _objective(model, reference, pairs)
    assert trainer.step_reports[0]["loss"] == pytest.approx(expected.item(), rel=1e-4, abs=1e-12)
    assert sum(losses).item() == pytest.approx(expected.item(), rel=1e-4, abs=1e-12)
    gradient = torch.cat([g.flatten() for g in torch.autograd.grad(expected, params)])
    actual = torch.cat([p.grad.flatten() for p in params])
    assert gradient.norm() > 0
    assert (actual - gradient).norm() / gradient.norm() < 1e-4


def _validate_decision(report):
    from skepticrl.training import grpo_paired

    return grpo_paired.review(
        report["panels"],
        report["continuous"],
        report["groups"],
        report["steps"],
        report["reloaded_sha256"],
    )


def test_trl_paired_run_stop_reload_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("trl", minversion="1.20.0")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from types import SimpleNamespace

    from check_grpo_step import _Probe, tiny_policy

    from skepticrl.agents import risk_pairs
    from skepticrl.models.mock import MockBackend
    from skepticrl.training import grpo_gpu as gpu
    from skepticrl.training import grpo_paired_audit as audit
    from skepticrl.training import grpo_paired_plan as design
    from skepticrl.training import grpo_paired_rollout as paired
    from skepticrl.training import grpo_panel as panel
    from skepticrl.training import grpo_pilot as spec
    from skepticrl.training import grpo_preflight as gate
    from skepticrl.training import grpo_trainer as trainer

    # Keep the actual TRL loop and simulator. Use toy tokens, model, scores and task pool.
    monkeypatch.setattr(design, "START", 50_200)
    monkeypatch.setattr(design, "schedule", lambda arm: {"next_unused_index": design.START})
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([1] * 124, 101))
    monkeypatch.setattr(
        panel, "PROMPTS_SHA256", "ce930373ac784b98d212f7c524cc66b9643041805270b58bdcc027f2c54e3301"
    )
    model, tok, _ = tiny_policy()
    monkeypatch.setattr(spec, "FULL_TENSORS", gpu.weights(model))
    monkeypatch.setattr(gate, "validate_preflight", lambda preflight: None)
    monkeypatch.setattr(
        gpu,
        "load_verified_full",
        lambda bundle: (deepcopy(model), tok, {"candidate_runtime": {"gpu": "tiny-test"}}),
    )
    monkeypatch.setattr(gpu, "GreedyControl", lambda *args: MockBackend("verify"))
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(gpu.torch.cuda, name, lambda: 0)

    def smoke_group(index, tokenizer, sampler, *, seed):
        toy = SimpleNamespace(
            processing_class=tokenizer,
            snapshots=[],
            state=SimpleNamespace(global_step=0),
            window=[],
        )
        return _Probe.sample_group(toy, sampler.model, index)

    monkeypatch.setattr(trainer, "collect_group", smoke_group)
    smoke = tmp_path / "smoke"
    gpu.run("smoke", tmp_path, smoke, None)
    streams = []

    def collect(index, tokenizer, sampler, *, seed):
        streams.append((index, seed))
        # A fully tied second window must not carry the first Adam update forward.
        return _fixture_pair(index, 16 <= index - design.START < 32)

    monkeypatch.setattr(paired, "collect_paired", collect)
    for label, offsets in [
        ("REVIEW", [(0, 0), (0, 0.1), (0, 0.1), (0, 0.2), (0, 0.2)]),
        ("HOLD", [(0, 0), (0.6, 0.6), (0, 0)]),
    ]:
        streams.clear()
        draws = iter(offsets)

        def probes(policy, tokenizer, *, draws=draws):
            low, high = next(draws)
            return [
                {
                    "case_id": k["case_id"],
                    "kind": k["kind"],
                    "scores": dict.fromkeys(gpu.continuous.TOOLS, -2.0)
                    | {"compute": -2.0 - (high if k["kind"] == "high" else low)},
                }
                for k in panel.panel_keys()[:64]
            ]

        monkeypatch.setattr(gpu.continuous, "collect", probes)
        root = tmp_path / label
        data = gpu.run("paired", tmp_path, root, smoke)
        assert spec.check(root, smoke=smoke) == data
        assert data["monitor"]["decision"] == label
        assert label in spec.decision_line(data)
        assert streams == [(design.START + i, 42) for i in range(16 * (len(offsets) - 2))]
        assert data["steps"][0]["adapter_changed"]
        assert data["steps"][0]["weighted"] != data["steps"][0]["raw"]
        if label == "HOLD":
            with pytest.raises(ValueError, match="completed three-update"):
                audit.audit(root, smoke)
            assert data["monitor"]["stopped_early"]
            assert "low_log_odds_rise" in data["monitor"]["reasons"]["step_1"]
            assert "reload_scores_changed" in data["monitor"]["reasons"]["after"]
            data["continuous"]["step_1"]["rows"] = data["continuous"]["before"]["rows"]
            with pytest.raises(ValueError, match="without an update alarm"):
                spec.check_steps(data)
            continue
        result = audit.audit(root, smoke)
        assert result["decision"] == "REVIEW"
        assert result["history_stats"]["change"]["gap"]["log_odds"]["mean"] == pytest.approx(0.2)
        assert result["post_hoc"]["all"]["weighted_covariance_by_step"][1] == 0
        assert data["steps"][1]["active_branches"] == 0
        assert not data["steps"][1]["adapter_changed"]
        assert data["steps"][2]["adapter_changed"]
        for mutate in (
            lambda r: r["groups"][0]["branches"]["clean"].update(weight=0.5),
            lambda r: r["groups"][1]["branches"]["conditional_fault"].update(fault="clean"),
            lambda r: r["groups"][1]["branches"]["clean"]["attempts"][0].update(reward=-10.0),
            lambda r: r["groups"][0].update(rollout_seed=43),
            lambda r: r["groups"][0].update(rl_index=0),
            lambda r: r["steps"][1].update(reference_sha256="bad"),
            lambda r: r["steps"][0]["weighted"].update(mean_reward=1),
            lambda r: r["monitor"].update(decision="HOLD"),
            lambda r: r["summary"]["raw"].update(mean_cost=0),
            lambda r: r["continuous"].pop("after"),
        ):
            bad = deepcopy(data)
            mutate(bad)
            with pytest.raises(ValueError):
                spec.check_steps(bad)
        bad = deepcopy(data)
        bad["continuous"]["step_2"]["rows"] = bad["continuous"]["step_3"]["rows"]
        assert "gap_order" in _validate_decision(bad)["reasons"]["after"]
        for kind, key in (("recoverable", "recoveries"), ("unavailable", "valid_refusals")):
            bad = deepcopy(data)
            row = next(r for r in bad["panels"]["after"]["rows"] if r["kind"] == kind)
            row.update(outcome="wrong_answer", success=False, abstained=False)
            assert key in _validate_decision(bad)["reasons"]["after"]
        bad = deepcopy(data)
        for row in bad["continuous"]["step_1"]["rows"]:
            row["scores"]["compute"] -= 0.6
        with pytest.raises(ValueError, match="continued"):
            spec.check_steps(bad)
        with pytest.raises(ValueError, match="smoke"):
            spec.check(root)
        (root / "report.md").write_text("corrupt")
        with pytest.raises(ValueError, match="hash"):
            spec.check(root, smoke=smoke)
