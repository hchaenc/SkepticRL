"""Single-GPU HF/PEFT control for the isolated synthetic behavior comparison."""

import hashlib
import json
import os
import re
import subprocess
from copy import deepcopy
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents import sft_service
from ..agents.loop import _unique_object
from ..agents.protocol import ENABLE_THINKING, MAX_TOKENS
from ..training.grpo_protocol import GRPO
from ..training.qwen_tokens import CONTEXT, EOS, TOKENIZER_DIR, load_tokenizer
from .base import BackendError, Completion

# SHA-256 of pinned safetensor bytes. Cache paths can instead use Xet object names.
SHARDS = {
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}
STACK = {"torch": "2.8.0", "cuda": "12.8", "transformers": "4.57.3", "peft": "0.17.1"}
_ARMS = ("base", *sft_service.ARMS)
_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def prompt_ids(tokenizer, messages, tools):
    """Match Qwen's non-thinking template, including the previous OpenAI tool calls."""
    history = deepcopy(messages)
    for message in history:
        for call in message.get("tool_calls") or []:
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"], object_pairs_hook=_unique_object)
    prompt = tokenizer.apply_chat_template(
        history,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=ENABLE_THINKING,
    )
    if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("Unexpected Qwen generation prefix")
    return tokenizer.encode(prompt, add_special_tokens=False)


def _message(text, prompt_tokens):
    # Extract only complete Hermes calls. Let the common loop score invalid calls,
    # schema errors and multiple calls, and handle retries on the same budget.
    raw = {"role": "assistant", "content": text}
    matches = _CALL.findall(text)
    if (
        not matches
        or text.count("<tool_call>") != len(matches)
        or text.count("</tool_call>") != len(matches)
    ):
        return raw
    calls = []
    try:
        for i, body in enumerate(matches):
            fn = json.loads(body, object_pairs_hook=_unique_object)
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                return raw
            args = json.dumps(fn["arguments"], ensure_ascii=False, allow_nan=False)
            calls.append(
                {
                    "type": "function",
                    "id": f"hf_{prompt_tokens}_{i}",
                    "function": {"name": fn["name"], "arguments": args},
                }
            )
    except (KeyError, ValueError, RecursionError):
        return raw
    return {
        "role": "assistant",
        "content": text.split("<tool_call>", 1)[0] or None,
        "tool_calls": calls,
    }


@lru_cache(maxsize=2)
def _vocabulary_size(tokenizer):
    # Fast tokenizer length may build a complete vocabulary. Assets are immutable here.
    return len(tokenizer)


def _decode(tokenizer, token_ids, prompt_tokens, max_tokens):
    vocab_size = _vocabulary_size(tokenizer)
    if (
        type(prompt_tokens) is not int
        or prompt_tokens < 1
        or type(max_tokens) is not int
        or not 0 < max_tokens <= MAX_TOKENS
        or prompt_tokens + max_tokens > CONTEXT
        or not isinstance(token_ids, list)
        or not 0 < len(token_ids) <= max_tokens
        or any(type(t) is not int or t < 0 or t >= vocab_size for t in token_ids)
        or EOS in token_ids[:-1]
        or (token_ids[-1] != EOS and len(token_ids) != max_tokens)
    ):
        raise ValueError("Invalid Qwen generated token sequence or budget")
    ended = token_ids[-1] == EOS
    text = tokenizer.decode(
        token_ids[:-1] if ended else token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    message = _message(text, prompt_tokens)
    reason = "tool_calls" if message.get("tool_calls") else "stop"
    return Completion(message, prompt_tokens, len(token_ids), reason if ended else "length"), text


def decode_completion(tokenizer, token_ids, prompt_tokens, max_tokens):
    """Replay from generated token IDs alone, including EOS in usage. No torch needed."""
    return _decode(tokenizer, token_ids, prompt_tokens, max_tokens)[0]


def _verify_shards(snapshot):
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())
    if (
        set(index["weight_map"].values()) != set(SHARDS)
        or (snapshot / "model.safetensors").exists()
    ):
        raise ValueError("Expected exactly the pinned three-shard checkpoint")
    hashes = {}
    for name, digest in SHARDS.items():
        with (snapshot / name).open("rb") as src:
            hashes[name] = hashlib.file_digest(src, "sha256").hexdigest()
        if hashes[name] != digest:
            raise ValueError(f"Qwen shard SHA-256 mismatch for {name}")
    return hashes


def _gpu_uuid(cuda):
    # nvidia-smi can list all four physical GPUs even when CUDA exposes only one.
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=15,
    ).split()
    if len(devices) == 1:
        if not devices[0].startswith("GPU-"):
            raise ValueError("Missing GPU UUID")
        return devices[0]

    pattern = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    if (
        len(devices) != 4
        or len({device.lower() for device in devices}) != 4
        or not all(re.fullmatch(pattern, device) for device in devices)
    ):
        raise ValueError("Expected four distinct full GPU UUIDs from nvidia-smi")
    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected not in devices:
        raise ValueError("CUDA_VISIBLE_DEVICES must match one full GPU UUID from nvidia-smi")

    reported = getattr(cuda.get_device_properties(0), "uuid", None)
    if reported is not None and str(reported).lower().removeprefix("gpu-") != selected[4:].lower():
        raise ValueError("Torch cuda:0 UUID disagrees with CUDA_VISIBLE_DEVICES")
    return selected


def _runtime():
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("HF control requires one visible BF16 CUDA GPU")
    packages = {name: version(name).split("+")[0] for name in STACK if name != "cuda"}
    if {**packages, "cuda": torch.version.cuda} != STACK:
        raise ValueError("HF control requires the frozen reference software stack")
    uuid = _gpu_uuid(torch.cuda)
    return {**STACK, "gpu": torch.cuda.get_device_name(0), "uuid": uuid}


def _attach(model, arm, path):
    """Same unmerged weights and PEFT casting checks as the independent probe."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    options = {
        "adapter_name": arm,
        "is_trainable": False,
        "autocast_adapter_dtype": False,
        "local_files_only": True,
    }
    if arm == sft_service.ARMS[0]:
        model = PeftModel.from_pretrained(model, str(path), **options)
    else:
        model.load_adapter(str(path), **options)
    model.set_adapter(arm)
    expected = load_file(str(path / "adapter_model.safetensors"))
    active = get_peft_model_state_dict(model, adapter_name=arm, save_embedding_layers=False)
    if (
        model.active_adapters != [arm]
        or not expected
        or active.keys() != expected.keys()
        or any(
            not torch.equal(v.detach().cpu(), expected[k].to(v.dtype)) for k, v in active.items()
        )
    ):
        raise ValueError(f"PEFT loaded different parameters for {arm}")
    return model.eval()


class HFSession:
    """One sequential pass through Base, Full and Selective, in that order."""

    def __init__(self, plan, train: Path, tokenizer_dir: Path = TOKENIZER_DIR):
        sft_service._check_plan(plan)
        if Path(sft_service.BASE).exists():
            raise ValueError("Local path shadows the pinned Qwen checkpoint")
        try:
            import torch
            from huggingface_hub.constants import HF_HUB_CACHE
            from transformers import Qwen3ForCausalLM
        except ImportError:
            raise ValueError("Install the pinned train extra for the HF control") from None

        self.runtime = _runtime()
        self.tokenizer = load_tokenizer(tokenizer_dir)
        snapshot = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3-4B" / "snapshots" / sft_service.PIN
        self.shards = _verify_shards(snapshot)
        self._staged = TemporaryDirectory()
        sft_service._stage(plan, train, Path(self._staged.name))
        base = Qwen3ForCausalLM.from_pretrained(
            sft_service.BASE,
            revision=sft_service.PIN,
            cache_dir=HF_HUB_CACHE,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            use_safetensors=True,
            local_files_only=True,
        )
        if (
            base.config._commit_hash != sft_service.PIN
            or base.config.eos_token_id != EOS
            or base.config._attn_implementation != "sdpa"
            or base.dtype != torch.bfloat16
        ):
            raise ValueError("Unexpected Qwen model, attention implementation or dtype")
        self.model = base.to("cuda:0").eval()
        self.arm = "base"

    def backend(self, arm: str, temperature: float, top_p: float = 1.0):
        if (
            type(temperature) not in (int, float)
            or temperature not in (0, GRPO.temperature)
            or type(top_p) not in (int, float)
            or top_p != GRPO.top_p
        ):
            raise ValueError("Unexpected HF control sampling settings")
        if self.arm is None:
            raise BackendError("HF session invalidated by an adapter load failure")
        if arm != self.arm:
            if arm not in _ARMS or _ARMS.index(arm) != _ARMS.index(self.arm) + 1:
                raise ValueError("HF control arm order must be base, full, selective")
            # PEFT may mutate the previous model before an adapter fails validation.
            self.arm = None
            self.model = _attach(self.model, arm, Path(self._staged.name) / arm)
            self.arm = arm
            if arm == _ARMS[-1]:
                self._staged.cleanup()
        return _Backend(self, arm, temperature, top_p)


class _Backend:
    def __init__(self, session, arm, temperature, top_p):
        self.session, self.arm = session, arm
        self.temperature, self.top_p = temperature, top_p
        self.last_raw = None

    def generate(self, messages, tools, *, max_tokens, seed) -> Completion:
        import torch
        from transformers import GenerationConfig

        self.last_raw = None
        if self.session.arm != self.arm or (
            self.arm != "base" and self.session.model.active_adapters != [self.arm]
        ):
            raise BackendError("Stale HF backend after adapter switch")
        if type(seed) is not int or type(max_tokens) is not int or not 0 < max_tokens <= MAX_TOKENS:
            raise ValueError("Invalid HF request seed or turn budget")
        tokenizer = self.session.tokenizer
        prefix = prompt_ids(tokenizer, messages, tools)
        if not prefix or len(prefix) + max_tokens > CONTEXT:
            raise BackendError("HF request exceeds the serving context")
        # Explicitly disable the checkpoint's top-k and generation defaults.
        sampling = (
            {"temperature": self.temperature, "top_p": self.top_p, "top_k": 0}
            if self.temperature
            else {}
        )
        cfg = GenerationConfig(
            max_new_tokens=max_tokens,
            do_sample=bool(self.temperature),
            **sampling,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=EOS,
            use_cache=True,
        )
        model = self.session.model
        device = next(model.parameters()).device
        ids = torch.tensor([prefix], device=device, dtype=torch.long)
        with (
            torch.inference_mode(),
            torch.random.fork_rng(devices=[0] if device.type == "cuda" else []),
        ):
            if device.type == "cuda":
                torch.cuda.manual_seed(seed)
            else:
                torch.random.default_generator.manual_seed(seed)
            output = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=cfg,
                use_model_defaults=False,
            )
        tokens = output[0, len(prefix) :].tolist()
        reply, text = _decode(tokenizer, tokens, len(prefix), max_tokens)
        self.last_raw = {"token_ids": tokens, "text": text}
        return reply
