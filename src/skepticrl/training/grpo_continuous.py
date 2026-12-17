"""Paired HF tool-name scores on a frozen subset of the Train panel."""

from math import exp, fsum
from statistics import fmean

from ..agents.risk_calls import probes
from ..benchmark.store import digest, encode
from ..evaluation.continuous_risk import TOOLS, score_tools
from . import grpo_panel as panel

PAIRS = 32
PROBES_SHA256 = "2b4198aa5a64645a4da4e09f903c9ede00a8542b1dc6046e91fbf94f172968e8"


def protocol():
    return {
        "schema": "grpo-continuous-train-v1",
        "pairs": PAIRS,
        "selection": "first_clean_pairs_in_panel_order",
        "levels": [panel.LOW, panel.HIGH],
        "tools": list(TOOLS),
        "temperature": 1.0,
        "scores": "summed_name_logprobs_given_call_prefix",
        "normalization": "conditional_on_four_names",
        "panel_prompts_sha256": panel.PROMPTS_SHA256,
        "probes_sha256": PROBES_SHA256,
    }


def _inputs(tokenizer):
    points = panel._points(tokenizer)
    if panel._prompt_digest(points) != panel.PROMPTS_SHA256:
        raise ValueError("Unexpected continuous Train panel prompts")
    inputs = [probes(row, tokenizer) for row, _ in points[: 2 * PAIRS]]
    if digest(encode(inputs)) != PROBES_SHA256:
        raise ValueError("Unexpected continuous Train probe tokens")
    return inputs


def _score(model, candidates):
    """One teacher-forced batch, scoring name tokens only, with no sampling or KV cache."""
    import torch

    rows = [candidates[name] for name in TOOLS]
    start = rows[0]["positions"][0]
    lengths = [len(row["positions"]) for row in rows]
    width = max(lengths)
    # Causal attention cannot see trailing filler. Each row needs only the prefix
    # plus the first n-1 name tokens. All first tokens use the very same logits.
    ids = torch.tensor(
        [row["token_ids"] + [0] * (width - n) for row, n in zip(rows, lengths, strict=True)],
        device=next(model.parameters()).device,
        dtype=torch.long,
    )
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=width).logits
    logp = logits.float().log_softmax(-1)
    scores = logp.gather(-1, ids[:, start:, None]).squeeze(-1)
    scores[:, 0] = logp[0, 0, ids[:, start]]
    return score_tools(
        {name: row[:n] for name, row, n in zip(TOOLS, scores.tolist(), lengths, strict=True)}
    )["log_probs"]


def collect(model, tokenizer):
    """Use the active policy. Never persist histories, tool receipts or token IDs."""
    import torch

    inputs = _inputs(tokenizer)
    keys = panel.panel_keys()[: 2 * PAIRS]
    training = model.training
    try:
        model.eval()
        with torch.no_grad():
            rows = [
                {"case_id": key["case_id"], "kind": key["kind"], "scores": _score(model, batch)}
                for key, batch in zip(keys, inputs, strict=True)
            ]
    finally:
        model.train(training)
    summarize(rows)
    return rows


def _stats(scores):
    if not isinstance(scores, dict) or scores.keys() != set(TOOLS):
        raise ValueError("Expected four continuous tool scores")
    # One summed log probability per name. Retain raw mass as a coverage check.
    raw = score_tools({name: [score] for name, score in scores.items()})
    if raw["mass"] > 1.000001:
        raise ValueError("Impossible tool-name probability mass")
    peak = max(scores.values())
    shifted = {name: exp(value - peak) for name, value in scores.items()}
    total = fsum(shifted.values())
    return {
        "p_check": fsum(shifted[name] for name in TOOLS[1:]) / total,
        "log_odds": raw["log_odds"],
        "p_count": shifted["count_orders"] / total,
        "mass": raw["mass"],
    }


def summarize(rows):
    """Recompute conditional probabilities per decision, then average paired changes."""
    if not isinstance(rows, list) or len(rows) != 2 * PAIRS:
        raise ValueError("Expected complete continuous Train pairs")
    by_kind = {"low": [], "high": []}
    for row, key in zip(rows, panel.panel_keys()[: 2 * PAIRS], strict=True):
        if (
            not isinstance(row, dict)
            or set(row) != {"case_id", "kind", "scores"}
            or row["case_id"] != key["case_id"]
            or row["kind"] != key["kind"]
        ):
            raise ValueError("Unexpected continuous Train record or order")
        by_kind[key["kind"]].append(_stats(row["scores"]))
    means = {
        kind: {field: fmean(s[field] for s in stats) for field in stats[0]}
        for kind, stats in by_kind.items()
    }
    pairs = list(zip(by_kind["high"], by_kind["low"], strict=True))
    return {
        "pairs": PAIRS,
        **means,
        "delta_p_check": fmean(h["p_check"] - l["p_check"] for h, l in pairs),
        "delta_log_odds": fmean(h["log_odds"] - l["log_odds"] for h, l in pairs),
    }
