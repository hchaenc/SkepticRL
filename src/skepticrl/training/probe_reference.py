"""Independent, teacher-forced Qwen3 and PEFT references for the SFT serving check."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents.schemas import tools_for
from ..agents.sft_service import ARMS, BASE, PIN, _check_plan, _stage
from ..benchmark.store import digest, encode
from ..env import make
from .dialogue import demonstrate
from .qwen_tokens import (
    EOS,
    TOKENIZER_DIR,
    TOKENIZER_FILES,
    load_tokenizer,
    tokenize_dialogue,
)

# These simulator seeds are outside all benchmark splits. Freeze choices before
# scoring. Forcing alternative tool names avoids relying only on near-certain tokens.
_FIXTURES = (
    # name, fault, risk, visible, zero-based action, tool names to score
    ("direct", "clean", 0.01, 100, 1, ("compute", "count_orders", "query_replica")),
    ("verify", "clean", 0.80, 100, 1, ("query_replica", "compute", "count_orders")),
    ("conflict", "conflict", 0.05, 100, 3, ("query_replica", "compute")),
    ("refusal", "unrecoverable", 0.80, 100, 3, ("abstain", "compute")),
    ("recovery", "truncation", 0.50, 100, 2, ("query_replica", "compute")),
    ("pagination", "clean", 0.05, 201, 1, ("query_orders", "query_replica")),
    ("freshness", "unrecoverable_stale", 0.80, 125, 3, ("count_orders", "get_metadata")),
)
PROBES_SHA256 = "c6a15300c04c8a560a9bc7d818b9e401bd6ec95a9c057cbb3de580817a521645"


def _inputs(tokenizer):
    """Render Standard AB as in training. Score P(tool name | prefix) at fixed indices."""
    probes = []
    for i, (label, fault, risk, n, turn, names) in enumerate(_FIXTURES):
        env = make(seed=8_200_000 + i, fault=fault, failure_rate=risk, visible=n, budget="wide")
        demo = demonstrate(env, "standard")
        if demo.trace[turn]["action"]["name"] != names[0]:
            raise ValueError("Probe action differs from the frozen demonstration")
        _, turns = tokenize_dialogue(
            demo.example(include_weighted=True), tools_for("clarified"), tokenizer
        )
        target = turns[turn]
        ids = target["input_ids"]
        prefix = ids[: target["prompt_length"]]
        start = prefix + tokenizer.encode('<tool_call>\n{"name": "', add_special_tokens=False)
        for name in names:
            tokens = start + tokenizer.encode(name, add_special_tokens=False)
            if name == names[0] and tokens != ids[: len(tokens)]:
                raise ValueError("Unexpected tool-name token boundary")
            probes.append(
                {
                    "name": f"{label}-{name}",
                    "token_ids": tokens,
                    "positions": list(range(len(start), len(tokens))),
                }
            )
    return probes


def _probe_hash(probes):
    return digest(encode([{k: p[k] for k in ("name", "token_ids", "positions")} for p in probes]))


def _record(plan, probes, runtime):
    if _probe_hash(probes) != PROBES_SHA256:
        raise ValueError("Unexpected frozen probe inputs")
    for probe in probes:
        scores = probe["scores"]
        if set(probe) != {"name", "token_ids", "positions", "scores"} or set(scores) != {
            "base",
            *ARMS,
        }:
            raise ValueError("Invalid probe reference arms")
        for values in scores.values():
            if (
                not isinstance(values, list)
                or len(values) != len(probe["positions"])
                or any(type(v) not in (float, int) or not math.isfinite(v) or v > 0 for v in values)
            ):
                raise ValueError("Invalid probe log probabilities")
    if set(runtime) != {"torch", "transformers", "peft", "gpu", "cuda"} or not all(
        isinstance(x, str) and x for x in runtime.values()
    ):
        raise ValueError("Invalid probe reference runtime")
    record = {
        "schema": "sft-probe-reference-v1",
        "model": BASE,
        "revision": PIN,
        "dtype": "bfloat16",
        "tokenizer_files": TOKENIZER_FILES,
        "plan_sha256": digest(encode(plan)),
        "probes_sha256": PROBES_SHA256,
        "runtime": runtime,
        "probes": probes,
    }
    return {**record, "sha256": digest(encode(record))}


def validate_reference_plan(reference, plan):
    """Validate the frozen scores against an independently reconstructed adapter plan."""
    try:
        expected = _record(plan, reference["probes"], reference["runtime"])
        if encode(reference) != encode(expected):
            raise ValueError
    except (AttributeError, KeyError, OverflowError, RecursionError, TypeError, ValueError):
        raise ValueError("Invalid probe reference or mismatched adapter plan") from None
    return expected


def validate_reference(reference, configs):
    """Validate even embedded references against the independently checked launch plan."""
    try:
        plan = next(iter(configs.values())).sft_launch["plan"]
        if any(encode(cfg.sft_launch["plan"]) != encode(plan) for cfg in configs.values()):
            raise ValueError
    except (AttributeError, KeyError, RecursionError, StopIteration, TypeError, ValueError):
        raise ValueError("Invalid probe reference or mismatched adapter plan") from None
    return validate_reference_plan(reference, plan)


def read_reference(path, configs):
    return validate_reference(json.loads(path.read_bytes()), configs)


def _score(model, probe):
    """Log probabilities of prompt token i come from the logits at i-1."""
    import torch

    device = next(model.parameters()).device
    ids = torch.tensor(probe["token_ids"], dtype=torch.long, device=device)
    pos = torch.tensor(probe["positions"], dtype=torch.long, device=device)
    logits = model(input_ids=ids.unsqueeze(0), logits_to_keep=pos - 1, use_cache=False).logits[0]
    return logits.float().log_softmax(-1).gather(1, ids[pos, None]).squeeze(1).tolist()


def _score_all(base, root, probes):
    """Run Base before attaching PEFT. Validate the two unmerged adapters after loading."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    model = base.eval()
    for arm in ("base", *ARMS):
        if arm != "base":
            path = root / arm
            options = {
                "adapter_name": arm,
                "is_trainable": False,
                "autocast_adapter_dtype": False,
                "local_files_only": True,
            }
            if arm == ARMS[0]:
                model = PeftModel.from_pretrained(base, str(path), **options)
            else:
                model.load_adapter(str(path), **options)
            model.set_adapter(arm)
            model.eval()
            expected = load_file(str(path / "adapter_model.safetensors"))
            active = get_peft_model_state_dict(model, adapter_name=arm, save_embedding_layers=False)
            if (
                not expected
                or active.keys() != expected.keys()
                or any(
                    not torch.equal(v.detach().cpu(), expected[k].to(v.dtype))
                    for k, v in active.items()
                )
            ):
                raise ValueError(f"PEFT loaded different parameters for {arm}")
        with torch.inference_mode():
            for probe in probes:
                probe.setdefault("scores", {})[arm] = _score(model, probe)


def _generate(plan, train, tokenizer_dir):
    from importlib.metadata import version

    try:
        import torch
        from transformers import Qwen3ForCausalLM
    except ImportError:
        raise ValueError("Install the pinned train extra to generate probe references") from None

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Probe generation requires a CUDA GPU with BF16 support")
    if Path(BASE).exists():
        raise ValueError("Local path shadows the pinned Qwen checkpoint")
    runtime = {
        "torch": version("torch"),
        "transformers": version("transformers"),
        "peft": version("peft"),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
    }
    probes = _inputs(load_tokenizer(tokenizer_dir))
    if _probe_hash(probes) != PROBES_SHA256:
        raise ValueError("Probe tokens differ from the frozen inputs")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _stage(plan, train, root)
        model = Qwen3ForCausalLM.from_pretrained(
            BASE,
            revision=PIN,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            use_safetensors=True,
        )
        if model.config._commit_hash != PIN or model.config.eos_token_id != EOS:
            raise ValueError("Unexpected Qwen checkpoint revision or EOS")
        _score_all(model.to("cuda"), root, probes)
    return _record(plan, probes, runtime)


def add_reference_command(commands):
    p = commands.add_parser(
        "sft-probe-reference",
        help="Generate independent Qwen/PEFT reference log probabilities before serving",
    )
    p.add_argument(
        "--checkpoints",
        type=Path,
        required=True,
        help="Train directory with both step-238 adapters",
    )
    p.add_argument(
        "--tokenizer", type=Path, default=TOKENIZER_DIR, help="Pinned Qwen3-4B tokenizer files"
    )
    p.add_argument("--out", type=Path, required=True, help="New private reference JSON")


def reference_command(args):
    from ..agents.sft_eval import _plan_json, evaluation_plan

    if args.out.exists():
        raise ValueError("Choose a new reference file")
    plan = _plan_json(*evaluation_plan("vllm", args.checkpoints))
    _check_plan(plan)
    reference = _generate(plan, args.checkpoints, args.tokenizer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        f.write(encode(reference) + b"\n")
    print(f"Saved {args.out} (SHA-256 {reference['sha256']})")
