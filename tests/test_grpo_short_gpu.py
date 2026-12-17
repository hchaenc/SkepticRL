"""Exercise the short-arm callbacks, real TRL optimizer and archive replay on CPU."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from skepticrl.training import grpo_pilot as spec


def test_cpu_short_arms_and_first_step_hold(tmp_path, monkeypatch):
    pytest.importorskip("trl", minversion="1.20.0")
    monkeypatch.syspath_prepend(str(Path(spec.__file__).resolve().parents[3] / "scripts"))
    from check_grpo_step import _Probe, tiny_policy

    from skepticrl.agents import risk_pairs
    from skepticrl.models.mock import MockBackend
    from skepticrl.training import grpo_gpu as gpu
    from skepticrl.training import grpo_panel as panel
    from skepticrl.training import grpo_preflight as gate
    from skepticrl.training import grpo_trainer as trainer

    # Use the same deterministic tokenizer debits as the Pilot panel fixture.
    monkeypatch.setattr(risk_pairs, "_encode_turn", lambda *args: ([1] * 124, 101))
    monkeypatch.setattr(
        panel, "PROMPTS_SHA256", "ce930373ac784b98d212f7c524cc66b9643041805270b58bdcc027f2c54e3301"
    )
    model, tok, _ = tiny_policy()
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

    streams = []

    def controller(index, tokenizer, sampler, *, seed):
        streams.append((index, seed))
        toy = SimpleNamespace(
            processing_class=tokenizer,
            snapshots=[],
            state=SimpleNamespace(global_step=0),
            window=[],
        )
        return _Probe.sample_group(toy, sampler.model, index)

    monkeypatch.setattr(trainer, "collect_group", controller)
    smoke = tmp_path / "smoke"
    gpu.run("smoke", tmp_path, smoke, None)

    # Before, each update and after reload. B's first alarm must survive a clean reload.
    offsets = iter([0.0] * 5 + [0.0, 0.6, 0.0])

    def collect(policy, tokenizer):
        assert policy.active_adapters == ["default"]
        delta = next(offsets)
        return [
            {
                "case_id": k["case_id"],
                "kind": k["kind"],
                "scores": dict.fromkeys(gpu.continuous.TOOLS, -2.0) | {"compute": -2.0 - delta},
            }
            for k in panel.panel_keys()[:64]
        ]

    monkeypatch.setattr(gpu.continuous, "collect", collect)
    reports = []
    for arm, n in (("a", 3), ("b", 1)):
        streams.clear()
        dest = tmp_path / arm
        result = gpu.run("short", tmp_path, dest, smoke, arm=arm)
        reports.append(spec.check(dest, smoke=smoke))
        assert reports[-1] == result
        assert result["plan"] == spec.plan("short", arm=arm)
        assert streams == [(i, 42) for i in result["plan"]["indices"][: n * 16]]
        assert [s["groups"] for s in result["steps"]] == [16] * n
        assert result["groups"][0]["policy_sha256"] == spec.FULL_TENSORS
        for step in result["steps"]:
            assert step["adapter_changed"] and step["reference_sha256"] == spec.FULL_TENSORS
        assert set(result["continuous"]) == {
            "before",
            "after",
            *(f"step_{i + 1}" for i in range(n)),
        }
        review = result["monitor"]
        assert review["stopped_early"] == (arm == "b")
        assert len(review["signals"]) == n
        assert all(signal["low"]["direct_submissions"] > 0 for signal in review["signals"])
        for mutate in (
            lambda r: r["groups"][0].update(rollout_seed=43),
            lambda r: r["groups"][0].update(risk=0.035),
            lambda r: r["plan"].update(arm="a" if r["plan"]["arm"] == "b" else "b"),
            lambda r: r["monitor"]["signals"][0]["low"].update(direct_tasks=-1),
            lambda r: r["panels"]["before"].update(policy_sha256="wrong"),
            lambda r: r["continuous"].pop("after"),
        ):
            bad = deepcopy(result)
            mutate(bad)
            with pytest.raises(ValueError):
                spec.check_steps(bad)
        bad = deepcopy(result)
        if arm == "a":
            for row in bad["continuous"]["step_1"]["rows"]:
                row["scores"]["compute"] -= 0.6
            with pytest.raises(ValueError, match="continued"):
                spec.check_steps(bad)
            bad = deepcopy(result)
            assert review["decision"] == "REVIEW"
            bad["continuous"]["step_2"] = bad["continuous"]["step_1"]
        else:
            assert review["decision"] == "HOLD"
            assert review["reasons"] == {"step_1": ["low_log_odds_rise"], "after": []}
            bad["continuous"]["step_1"]["rows"] = bad["continuous"]["before"]["rows"]
        with pytest.raises(ValueError):
            spec.check_steps(bad)

    from skepticrl.training.grpo_short import compare

    comparison = compare(*reports)
    assert "| 1 | A | 10/16 |" in comparison and "| 1 | B | 10/16 |" in comparison
    assert "| 2 | A |" not in comparison and "low_log_odds_rise" in comparison
    with pytest.raises(ValueError, match="A then B"):
        compare(*reversed(reports))
