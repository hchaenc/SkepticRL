"""No model download, training, generation, or access to the evaluation split."""

import math
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from skepticrl.training import grpo_continuous as diagnostic
from skepticrl.training import grpo_panel as panel
from skepticrl.training.qwen_tokens import TOKENIZER_DIR


@pytest.fixture
def rows():
    def scores(kind):
        mass = (0.6, 0.1, 0.05, 0.05) if kind == "low" else (0.1, 0.15, 0.1, 0.05)
        return dict(zip(diagnostic.TOOLS, map(math.log, mass), strict=True))

    return [
        {"case_id": row["case_id"], "kind": row["kind"], "scores": scores(row["kind"])}
        for row in panel.panel_keys()[:64]
    ]


def test_conditional_probability_uses_all_three_checks_and_paired_log_odds(rows):
    result = diagnostic.summarize(rows)
    assert result["pairs"] == diagnostic.protocol()["pairs"] == 32
    assert result["low"] == pytest.approx(
        {"p_check": 0.25, "p_count": 0.125, "mass": 0.8, "log_odds": -math.log(3)}
    )
    assert result["high"]["p_check"] == pytest.approx(0.75)
    assert result["high"]["mass"] == pytest.approx(0.4)
    assert result["delta_p_check"] == pytest.approx(0.5)
    assert result["delta_log_odds"] == pytest.approx(math.log(9))
    rows[0]["scores"] = dict.fromkeys(diagnostic.TOOLS, -1000.0)
    assert diagnostic.summarize(rows)["low"]["p_check"] == pytest.approx(0.25 + 0.5 / 32)


@pytest.mark.parametrize("bad", [True, 0.01, None, math.nan, -math.inf, 0.0])
def test_invalid_log_scores_and_impossible_mass(rows, bad):
    rows[0]["scores"]["compute"] = bad
    with pytest.raises(ValueError):
        diagnostic.summarize(rows)


def test_reject_noncanonical_inputs(rows):
    for bad in (rows[:-2], rows[::-1], [rows[0], *rows[:-1]], [*rows, rows[0]]):
        with pytest.raises(ValueError):
            diagnostic.summarize(bad)
    rows[0]["scores"].pop("get_metadata")
    with pytest.raises(ValueError):
        diagnostic.summarize(rows)
    rows[0]["messages"] = []
    with pytest.raises(ValueError):
        diagnostic.summarize(rows)


def test_batch_matches_single_forwards_and_restores_training(monkeypatch):
    torch = pytest.importorskip("torch")
    names = ([1], [2, 3], [4, 3, 2], [5, 2])
    batch = {
        tool: {"token_ids": [6, 7, *suffix], "positions": list(range(2, 2 + len(suffix)))}
        for tool, suffix in zip(diagnostic.TOOLS, names, strict=True)
    }

    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.arange(8).float())
            self.calls = 0

        def forward(self, input_ids, use_cache, logits_to_keep):
            assert not self.training and not torch.is_grad_enabled() and not use_cache
            self.calls += 1
            logits = -(self.p - input_ids[:, -logits_to_keep:, None]).abs()
            return SimpleNamespace(logits=logits)

    model = SmallModel()
    monkeypatch.setattr(diagnostic, "_inputs", lambda tokenizer: [batch] * 64)
    rng = torch.get_rng_state()
    observed = diagnostic.collect(model, None)
    assert model.calls == 64 and model.training and torch.equal(rng, torch.get_rng_state())
    assert all(set(row) == {"case_id", "kind", "scores"} for row in observed)
    for tool, suffix in zip(diagnostic.TOOLS, names, strict=True):
        previous = 7
        expected = 0
        for token in suffix:
            expected += -(abs(previous - token)) - math.log(
                sum(math.exp(-abs(previous - j)) for j in range(8))
            )
            previous = token
        assert observed[0]["scores"][tool] == pytest.approx(expected)

    def fail(*args):
        raise ValueError("bad forward")

    monkeypatch.setattr(diagnostic, "_score", fail)
    with pytest.raises(ValueError, match="bad forward"):
        diagnostic.collect(model, None)
    assert model.training


def test_changed_inputs_stop_before_forward(monkeypatch):
    monkeypatch.setattr(panel, "_points", lambda tokenizer: [])
    with pytest.raises(ValueError, match="prompts"):
        diagnostic._inputs(None)
    monkeypatch.setattr(panel, "_prompt_digest", lambda points: panel.PROMPTS_SHA256)
    with pytest.raises(ValueError, match="tokens"):
        diagnostic._inputs(None)


def test_private_tokenizer_matches_frozen_panel():
    if not (TOKENIZER_DIR / "tokenizer.json").is_file() or find_spec("transformers") is None:
        pytest.skip("Private pinned tokenizer absent")
    from skepticrl.training.grpo_adapter import training_tokenizer

    assert len(diagnostic._inputs(training_tokenizer())) == 64
