"""Local, labeled side of the Full first-decision study. Export only public requests."""

import hashlib
import json
from collections import Counter

from ..agents import risk_calls
from ..benchmark.store import digest, encode
from ..models import hf_behavior
from .decision_dev import dev_points
from .decision_sft import sft_points
from .dialogue import json_line
from .qwen_tokens import TOKENIZER_DIR, load_tokenizer


def _points(tokenizer, archive, overlap):
    for meta, prompt, env in sft_points(tokenizer):
        yield meta, prompt, env, None
    for prompt, env, teacher, outcome in dev_points(
        tokenizer=tokenizer, archive=archive, overlap=overlap
    ):
        pages = sum(
            msg["tool_calls"][0]["function"]["name"] == "query_orders"
            for msg in prompt.messages[2::2]
        )
        yield (
            {
                "split": "dev",
                "task_id": prompt.task_id,
                "risk": prompt.failure_rate,
                "paired": True,
                "natural": False,
                "clean": True,
                "pages": pages,
                "teacher": teacher,
            },
            prompt,
            env,
            outcome,
        )


def _wire(prompt, generate):
    # Preserve field order through JSON. Only messages and tools enter the HF template.
    return json_line({"messages": prompt.messages, "tools": prompt.tools, "generate": generate})


def _receipt(tokens, prompt, tokenizer, env):
    ids = risk_calls.chat_ids(prompt, tokenizer)
    reply = hf_behavior.decode_completion(tokenizer, tokens, len(ids), risk_calls.MAX_TOKENS)
    decision = risk_calls.greedy_record(reply, json.loads(prompt.messages[1]["content"])["op"])
    return risk_calls.greedy_outcome(decision, env)


def review(archive, *, export=None, records=None, visit=None):
    """Rebuild each environment locally, including when verifying a GPU result."""
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    overlap = Counter()
    rows, hasher = [], hashlib.sha256()
    for i, (meta, prompt, env, outcome) in enumerate(_points(tokenizer, archive, overlap)):
        generate = meta["split"] != "dev"
        if generate != (outcome is None):
            raise ValueError("Expected archived greedy decisions on Dev only")
        wire = _wire(prompt, generate)
        hasher.update(wire)
        if export is not None:
            export.write(wire)
        scores = None
        if records is not None:
            record = records[i]
            if record["request_sha256"] != digest(wire):
                raise ValueError("Decision row bound to the wrong prefix")
            if generate:
                outcome = _receipt(record["tokens"], prompt, tokenizer, env)
            elif record["tokens"] is not None:
                raise ValueError("Cannot overwrite a Dev outcome")
            scores = record["scores"]
        if visit is not None:
            visit(meta, prompt, tokenizer, env)
        rows.append({**meta, "outcome": outcome, "scores": scores})
    if records is not None and len(records) != len(rows):
        raise ValueError("Unexpected decision count")
    plan = {
        "requests_sha256": hasher.hexdigest(),
        "labels_sha256": digest(
            encode(
                [{k: v for k, v in row.items() if k not in ("scores", "outcome")} for row in rows]
            )
        ),
        "counts": dict(Counter(row["split"] for row in rows)),
        "dev_overlap": dict(overlap),
    }
    return plan, rows
