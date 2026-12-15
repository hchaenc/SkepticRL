"""Qwen3-4B assistant targets, each paired with its real non-thinking generation prefix."""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..agents.protocol import ENABLE_THINKING, MAX_TOKENS
from ..agents.study import REVISION
from ..scenario import Settings
from .corpus import _digests
from .supervision import OPTIONAL_ROUTE_WEIGHT

TOKENIZER_DIR = Path("artifacts/tokenizers/qwen3-4b") / REVISION
TOKENIZER_FILES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
LIBRARIES = {"transformers": "4.57.3", "tokenizers": "0.22.1", "jinja2": "3.1.6"}
CONTEXT = 16_384  # scripts/serve_qwen.sh
EPISODE = Settings.max_generation_tokens
EOS = 151645
ARMS = ("full", "selective", "weighted")


def load_tokenizer(root: Path):
    """Only open pinned assets. Do not import the optional stack in the base CLI."""
    if _digests(root, TOKENIZER_FILES) != TOKENIZER_FILES:
        raise ValueError("Qwen tokenizer checksum mismatch")
    try:
        installed = {name: version(name) for name in LIBRARIES}
    except PackageNotFoundError:
        installed = {}
    if installed != LIBRARIES:
        raise ValueError(
            "Install the pinned tokenizer dependencies with uv sync --locked --inexact --extra sft"
        )
    from transformers import Qwen2TokenizerFast

    tokenizer = Qwen2TokenizerFast.from_pretrained(root, local_files_only=True)
    expected = json.loads((root / "tokenizer_config.json").read_bytes())["chat_template"]
    if tokenizer.chat_template != expected or tokenizer.eos_token_id != EOS or ENABLE_THINKING:
        raise ValueError("Unexpected Qwen chat template, EOS or thinking setting")
    return tokenizer


def _encode_turn(tokenizer, tools, history, message):
    # The template omits the empty think block on past calls. Slicing one rendering
    # of the entire conversation would give the wrong prefixes on earlier turns.
    options = {"tools": tools, "tokenize": False, "enable_thinking": ENABLE_THINKING}
    prompt = tokenizer.apply_chat_template(history, add_generation_prompt=True, **options)
    chat = tokenizer.apply_chat_template(
        [*history, message], add_generation_prompt=False, **options
    )
    if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("Unexpected Qwen generation prefix")
    if not chat.startswith(prompt) or not chat.endswith("<|im_end|>\n"):
        raise ValueError("Assistant span does not align with the generation prefix")
    # EOS consumes one generated token. The line break following it belongs to history.
    target = chat[len(prompt) : -1]
    start, end = "<tool_call>\n", "\n</tool_call><|im_end|>"
    if not target.startswith(start) or not target.endswith(end):
        raise ValueError("Expected a single complete Qwen tool call")
    if json.loads(target[len(start) : -len(end)]) != message["tool_calls"][0]["function"]:
        raise ValueError("Rendered tool call differs from the teacher action")
    ids = tokenizer.encode(chat[:-1], add_special_tokens=False)
    reply = tokenizer.encode(target, add_special_tokens=False)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    if not reply or reply[-1] != EOS or EOS in reply[:-1] or ids != prefix + reply:
        raise ValueError("Assistant token boundary or EOS mismatch")
    return ids, len(prefix)


def check_limits(prefix: int, completion: int, remaining: int, terminal: bool) -> int:
    allowance = min(MAX_TOKENS, remaining)
    if not 0 < completion <= allowance or (completion == remaining and not terminal):
        raise ValueError("Generation exceeds turn or episode allowance")
    if prefix < 1 or prefix + allowance > CONTEXT:
        raise ValueError("Prompt plus requested allowance exceeds serving context")
    return remaining - completion


def tokenize_dialogue(example, tools, tokenizer):
    """Return updated chat and one prefix/target pair per call, leaving the source intact."""
    messages, loss = example["messages"], example["loss"]
    if len(messages) < 3 or len(messages) % 2 != 1 or len(messages) // 2 > Settings.max_tool_calls:
        raise ValueError("Invalid dialogue length")
    if set(loss) != set(ARMS) or any(len(values) != len(messages) for values in loss.values()):
        raise ValueError("Loss arrays must align with all messages")
    if any(values[0] or any(values[1::2]) for values in loss.values()):
        raise ValueError("Context must have zero supervision")
    history = messages[:2]
    remaining = EPISODE
    turns = []
    for i in range(2, len(messages), 2):
        message = messages[i]
        terminal = i == len(messages) - 1
        name = message["tool_calls"][0]["function"]["name"]
        if message["role"] != "assistant" or terminal != (name in ("submit_answer", "abstain")):
            raise ValueError("Unexpected assistant or terminal action")
        weights = {arm: loss[arm][i] for arm in ARMS}
        if tuple(weights.values()) != (1, 1, 1) and (
            terminal or tuple(weights.values()) != (1, 0, OPTIONAL_ROUTE_WEIGHT)
        ):
            raise ValueError("Invalid supervision for assistant call")
        ids, prefix = _encode_turn(tokenizer, tools, history, message)
        remaining = check_limits(prefix, len(ids) - prefix, remaining, terminal)
        turns.append({"input_ids": ids, "prompt_length": prefix, "loss": weights})
        history.append(message)
        if not terminal:
            tool = messages[i + 1]
            feedback = json.loads(tool["content"])
            if tool["role"] != "tool" or feedback["remaining_tokens"] != EPISODE:
                raise ValueError("Expected original scripted feedback")
            feedback["remaining_tokens"] = remaining
            history.append({**tool, "content": json.dumps(feedback, separators=(",", ":"))})
    return {"messages": history, "loss": loss}, turns


def training_example(turn: dict, arm: str) -> dict:
    """Expand a span to unshifted causal labels and per-token loss weights, without padding."""
    if arm not in ARMS:
        raise ValueError(f"Unknown supervision arm: {arm}")
    ids, prefix, weight = turn["input_ids"], turn["prompt_length"], turn["loss"][arm]
    if not 0 < prefix < len(ids) or ids[-1] != EOS:
        raise ValueError("Invalid stored assistant span")
    masked = prefix if weight else len(ids)
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * masked + ids[masked:],
        "loss_weights": [0] * masked + [weight] * (len(ids) - masked),
    }


def training_examples(path: Path, arm: str):
    """Stream one arm. Dropped targets still appear in the history of later calls."""
    with path.open("rb") as f:
        for line in f:
            for turn in json.loads(line)["turns"]:
                example = training_example(turn, arm)
                if example["loss_weights"][-1]:
                    yield example
