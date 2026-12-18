"""End-to-end continuation checks without loading a 4B checkpoint or touching Test."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from skepticrl.training import decision_data

ROOT = Path(__file__).resolve().parents[1]
W = "decision_weighted"
C = "continued_full"


@pytest.mark.parametrize(
    "args",
    [
        ["train"],
        ["train", "--arm", "weighted"],
        ["audit", "--resume"],
        ["tiny", "--arm", C],
        ["check", "--resume"],
        ["train", "--arm", W, "--stop-after", "1"],
        ["train", "--arm", W, "--learning-rate", "0.1"],
    ],
)
def test_cli_has_no_implicit_training_or_sweep(args):
    main = runpy.run_path(str(ROOT / "scripts/run_decision_sft.py"))["main"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_default_cli_audits_only(monkeypatch, capsys):
    main = runpy.run_path(str(ROOT / "scripts/run_decision_sft.py"))["main"]
    monkeypatch.setattr(decision_data, "load", lambda: ("a", "b"))
    monkeypatch.setattr(decision_data, "audit", lambda data, frozen: [data, frozen])
    main([])
    assert json.loads(capsys.readouterr().out) == ["b", "a"]


@pytest.fixture
def trainer():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from skepticrl.training import decision_trainer

    return decision_trainer


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.chdir(ROOT)
    return decision_data.public_plan()


def test_real_frozen_masks_if_private_inputs_available(plan):
    if (
        not (
            ROOT / "artifacts/3d3/train/full/step-000238/adapter/adapter_model.safetensors"
        ).is_file()
        or not (ROOT / "artifacts/training/v1/sft-protocol/report.json").is_file()
    ):
        pytest.skip("Local SFT handoff unavailable")
    pytest.importorskip("transformers")
    frozen, data = decision_data.load()
    assert frozen == plan
    result = decision_data.audit(data, frozen)
    assert result["first_decisions"] == 546
    assert result["arms"][C] == {
        "targets": 268996,
        "weight_sum": 268996,
        "calls": 5110,
        "forward_tokens": 14758905,
    }
    assert result["arms"][W] == {**result["arms"][C], "weight_sum": 273910}


def test_paired_tiny_run_resume_and_offline_check(trainer, plan, tmp_path, monkeypatch):
    data = trainer.tiny_data()
    uninterrupted = trainer.run(tmp_path / "uninterrupted", plan, data, W, tiny=True)
    root = tmp_path / "pair"
    control = trainer.run(root, plan, data, C, tiny=True)
    assert control["initial_sha256"] == uninterrupted["initial_sha256"]
    assert control["weights_sha256"] != uninterrupted["weights_sha256"]
    assert control["training"]["labels"] == uninterrupted["training"]["labels"] == 648
    assert control["training"]["weight_sum"] == 648
    assert uninterrupted["training"]["weight_sum"] == 648 + 48 * 9
    assert control["validation"]["val_targets_sha256"] == data.target_hash
    assert "candidate_update" not in control
    with pytest.raises(ValueError, match="existing arm"):
        trainer.run(root, plan, data, C, tiny=True)

    update = trainer._update

    def interrupt(model, optimizer, data, group, arm, config):
        if group["update"] == 11:
            raise RuntimeError("interrupted")
        return update(model, optimizer, data, group, arm, config)

    monkeypatch.setattr(trainer, "_update", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        trainer.run(root, plan, data, W, tiny=True)
    out = root / "tiny" / W
    before = json.loads((out / "step-000008" / "progress.json").read_text())
    assert len(before["updates"]) == 8 and before["validation"] == []
    assert not (out / "summary.json").exists()
    with pytest.raises(ValueError, match="checkpoint"):
        trainer.check(root, plan, data, tiny=True)

    visited = []

    def resumed_step(model, optimizer, data, group, arm, config):
        visited.append(group["update"])
        return update(model, optimizer, data, group, arm, config)

    monkeypatch.setattr(trainer, "_update", resumed_step)
    resumed = trainer.run(root, plan, data, W, tiny=True, resume=True)
    assert visited == list(range(9, 49))
    assert resumed["weights_sha256"] == uninterrupted["weights_sha256"]
    assert resumed["validation"] == uninterrupted["validation"]
    assert resumed["decision_loss"] == uninterrupted["decision_loss"]
    assert trainer.check(root, plan, data, tiny=True) == {C: control, W: resumed}
    assert trainer.run(root, plan, data, W, tiny=True, resume=True) == resumed
    assert len(visited) == 40
    final = out / "step-000048"
    progress = json.loads((final / "progress.json").read_bytes())
    assert len(progress["validation"]) == 1 and progress["validation"][0]["update"] == 48
    for step, lr in ((1, 2.5e-6), (4, 1e-5), (48, 1e-6)):
        assert progress["updates"][step - 1]["lr"] == pytest.approx(lr)

    for field in (
        "loss",
        "lr",
        "weight_sum",
        "decision_count",
        "unweighted_nll_sum",
        "decision_nll_sum",
    ):
        bad = deepcopy(progress)
        bad["updates"][5][field] += 1
        with pytest.raises(ValueError, match="objective"):
            trainer._check_progress(bad, data, W, plan["training"])
    bad = deepcopy(progress)
    bad["validation"][0]["val_tokens_optional"] += 1
    with pytest.raises(ValueError, match="validation"):
        trainer._check_progress(bad, data, W, plan["training"])
    bad = deepcopy(progress)
    bad["validation"][0]["val_loss_optional"] += 1
    with pytest.raises(ValueError, match="unweighted loss"):
        trainer._check_progress(bad, data, W, plan["training"])
    summary = out / "summary.json"
    original = summary.read_bytes()
    summary.unlink()
    assert trainer.run(root, plan, data, W, tiny=True, resume=True) == resumed
    assert summary.read_bytes() == original and len(visited) == 40
    summary.write_text("{}")
    with pytest.raises(ValueError, match="summary"):
        trainer.check(root, plan, data, tiny=True)
    with pytest.raises(ValueError, match="summary"):
        trainer.run(root, plan, data, W, tiny=True, resume=True)
    assert summary.read_text() == "{}"
    summary.write_bytes(original)
    (final / "adapter" / "adapter_model.safetensors").write_bytes(b"wrong adapter")
    with pytest.raises(ValueError, match="integrity"):
        trainer.run(root, plan, data, W, tiny=True, resume=True)
    with pytest.raises(ValueError, match="integrity"):
        trainer.check(root, plan, data, tiny=True)


def test_arm_and_plan_binding_precede_updates(trainer, plan, tmp_path, monkeypatch):
    data = trainer.tiny_data()
    changed = deepcopy(plan)
    changed["training"]["learning_rate"] = 0.01
    with pytest.raises(ValueError, match="modified plan"):
        trainer.run(tmp_path, changed, data, W, tiny=True)
    with pytest.raises(ValueError, match="existing arm"):
        trainer.run(tmp_path, plan, data, W, tiny=True, resume=True)
    _, proof = trainer._tiny_model(plan["training"])
    path = tmp_path / "tiny"
    trainer._start(path / C, plan, data, C, proof, True, False)
    other = {**proof, "random_adapter_sha256": "different"}
    with pytest.raises(ValueError, match="share"):
        trainer._start(path / W, plan, data, W, other, True, False)
    with pytest.raises(ValueError, match="different"):
        trainer._start(path / C, plan, data, C, other, True, True)
    (path / C).rename(path / W)
    with pytest.raises(ValueError, match="arm changed"):
        trainer.run(tmp_path, plan, data, W, tiny=True, resume=True)
