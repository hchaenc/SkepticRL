"""Exercise the real PEFT training loop offline with a small random Qwen3."""

import json

import pytest

from skepticrl.benchmark.store import digest, encode
from skepticrl.training.alignment import update_groups
from skepticrl.training.qwen_tokens import EOS, training_example
from skepticrl.training.sft import Plan, settings

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from safetensors.torch import load_file

from skepticrl.training import lora, trainer


def _turn(ids, start, optional=False):
    return {
        "input_ids": ids + [EOS],
        "prompt_length": start,
        "loss": {"full": 1, "selective": int(not optional), "weighted": 0.2 if optional else 1},
    }


@pytest.fixture
def plan():
    rows = {
        0: [_turn([1, 2, 3, 4], 2), _turn([2, 7, 4, 5, 6, 7], 5, True)],
        1: [_turn([3, 4, 5], 2)],
        2: [_turn([5, 3, 7, 2, 6], 2), _turn([3, 1], 1, True)],
    }
    return Plan(
        list(update_groups([0, 1])),
        [2],
        rows.__getitem__,
        digest(encode({2: digest(encode(rows[2]))})),
        {"alignment": {"updates": 238}},
    )


def test_alignment_matches_dense_reference_with_padding(plan):
    model = lora.build_model(settings(plan, "tiny", 2)).eval()
    turns = plan.read(0)
    with torch.no_grad():
        nll, weights = lora.token_losses(model, [training_example(t, "weighted") for t in turns])
        expected = []
        for t in turns:
            ids = torch.tensor([t["input_ids"]])
            start = t["prompt_length"]
            logits = model(input_ids=ids).logits[0, start - 1 : -1]
            expected.append(
                torch.nn.functional.cross_entropy(logits, ids[0, start:], reduction="none")
            )
    torch.testing.assert_close(nll, torch.cat(expected))
    torch.testing.assert_close(weights, torch.tensor([1.0, 1.0, 1.0, 0.2, 0.2]))
    row = training_example(turns[0], "full")
    row["loss_weights"][-1] = 0
    with pytest.raises(ValueError, match="mask"):
        lora.token_losses(model, [row])


def test_one_normalized_step_per_group(plan):
    rows = list(plan.examples(plan.groups[0], "weighted"))
    gradients = []
    for batch_size in (1, 2):
        cfg = settings(plan, "tiny", batch_size)
        model = lora.build_model(cfg)
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable) == 14
        assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
        opt = torch.optim.AdamW(trainable)
        stats = lora.train_update(model, opt, rows, cfg, 1)
        assert stats["weight_sum"] == pytest.approx(5.4)
        assert stats["labels"] == 7
        assert stats["turns"] == 3
        assert all(opt.state[p]["step"] == 1 for p in trainable)
        gradients.append([p.grad.clone() for p in trainable])
    torch.testing.assert_close(gradients[0], gradients[1], atol=1e-6, rtol=1e-4)
    assert any(torch.count_nonzero(g) for g in gradients[0])
    assert lora.learning_rate(cfg, 12) == 1e-4
    assert lora.learning_rate(cfg, 238) == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="weight"):
        lora.train_update(model, opt, [], cfg, 1)


def test_validation_scores_all_calls_and_restores_mode(plan):
    model = lora.build_model(settings(plan, "tiny", 2)).train()
    metrics = lora.validate(model, plan, 2)
    assert model.training
    assert metrics["val_tokens_all"] == 6
    assert metrics["val_tokens_required"] == 4
    assert metrics["val_tokens_optional"] == 2
    assert metrics["val_targets_sha256"] == plan.target_hash
    plan.target_hash = "stale"
    model.eval()
    with pytest.raises(ValueError, match="fingerprint"):
        lora.validate(model, plan, 1)
    assert not model.training


def test_real_training_refuses_cpu_before_download(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for mode in ("pilot", "train"):
        with pytest.raises(ValueError, match="CUDA"):
            lora.build_model({"mode": mode})


def test_resumed_adapters_equal_uninterrupted_and_share_initialization(plan, tmp_path):
    cfg = settings(plan, "tiny", 2)
    run = trainer.run_training
    baseline = run(plan, cfg, "full", tmp_path / "baseline")
    paused = run(plan, cfg, "full", tmp_path, stop_after=1)
    assert not paused["completed"] and "candidate_update" not in paused
    full = run(plan, cfg, "full", tmp_path, resume=True)
    selective = run(plan, cfg, "selective", tmp_path)
    assert baseline["initial_sha256"] == full["initial_sha256"] == selective["initial_sha256"]
    assert full["training"]["labels"] == 14
    assert selective["training"]["labels"] == 10
    assert full["candidate_update"] in (1, 2)
    assert "primary_update" not in full
    for result in [baseline, full, selective]:
        assert result["updates"] == 2 and result["completed"]
        assert [v["val_tokens_all"] for v in result["validation"]] == [6, 6]
    final = "tiny/full/step-000002/adapter/adapter_model.safetensors"
    expected = load_file(str(tmp_path / "baseline" / final))
    actual = load_file(str(tmp_path / final))
    assert actual.keys() == expected.keys()
    assert all(torch.equal(value, expected[k]) for k, value in actual.items())
    assert run(plan, cfg, "full", tmp_path, resume=True) == full
    with pytest.raises(ValueError, match="resume"):
        run(plan, cfg, "full", tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        run(plan, settings(plan, "tiny", 1), "full", tmp_path, resume=True)
    with pytest.raises(ValueError, match="rewind"):
        run(plan, cfg, "full", tmp_path, resume=True, stop_after=1)


def test_checkpoint_integrity_and_missing_candidates(plan, tmp_path):
    cfg = settings(plan, "tiny", 1)

    def run(resume):
        return trainer.run_training(plan, cfg, "selective", tmp_path, resume=resume)

    run(False)
    out = tmp_path / "tiny/selective"
    latest = out / "step-000002"
    prior = out / "step-000001"
    assert json.loads((latest / "progress.json").read_bytes())["updates"][-1]["update"] == 2
    (prior / "adapter/adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        run(True)
    prior.rename(out / "lost-1")
    with pytest.raises(ValueError, match="invalid checkpoint"):
        run(True)
    (latest / "state.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        run(True)
    latest.rename(out / "lost-2")
    with pytest.raises(ValueError, match="recorded checkpoint"):
        run(True)
