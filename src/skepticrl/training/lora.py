"""Single-device Qwen3 LoRA and token-weighted causal loss. Imported only for training."""

import math

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from .alignment import ValidationLosses
from .partition import MAX_LENGTH
from .qwen_tokens import EOS, training_example
from .sft import batches

PAD = 151643


def build_model(config):
    """Keep the tiny CPU path entirely offline. Real runs use the pinned BF16 checkpoint."""
    tiny = config["mode"] == "tiny"
    if not tiny and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("Pilot and train require BF16 CUDA. Use --mode tiny for CPU checks")
    torch.manual_seed(config["seed"])
    if tiny:
        base = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=151936,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                tie_word_embeddings=True,
                max_position_embeddings=MAX_LENGTH,
                pad_token_id=PAD,
                eos_token_id=EOS,
                attn_implementation="sdpa",
            )
        )
    else:
        base = Qwen3ForCausalLM.from_pretrained(
            config["model"],
            revision=config["revision"],
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
            trust_remote_code=False,
        )
        if base.config._commit_hash != config["revision"] or base.config.eos_token_id != EOS:
            raise ValueError("Qwen checkpoint revision or EOS mismatch")
        base.to("cuda")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Reset before injection so base construction never changes the adapter draw.
    torch.manual_seed(config["seed"])
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM, bias="none", revision=config["revision"], **config["lora"]
        ),
    )
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ValueError("Expected trainable adapter parameters only")
    return model


def token_losses(model, rows):
    """Compute unreduced CE only for target predictions, in row-major order.

    logits_to_keep selects the union of prediction positions across the batch.
    This avoids a full sequence by vocabulary tensor for long tool histories.
    """
    width = max(len(row["input_ids"]) for row in rows)
    if width > MAX_LENGTH:
        raise ValueError("Refusing to truncate an SFT example")
    inputs, masks, labels, weights = [], [], [], []
    for row in rows:
        n = len(row["input_ids"])
        if (
            n < 2
            or row["labels"][0] != -100
            or row["input_ids"][-1] != EOS
            or any(len(row[k]) != n for k in ("attention_mask", "labels", "loss_weights"))
        ):
            raise ValueError("Invalid unpadded causal input")
        pad = width - n
        inputs.append(row["input_ids"] + [PAD] * pad)
        masks.append(row["attention_mask"] + [0] * pad)
        labels.append(row["labels"][1:] + [-100] * pad)
        weights.append(row["loss_weights"][1:] + [0] * pad)
    # Positions index prediction logits. Labels and weights have already moved by one.
    target = torch.tensor(labels, dtype=torch.long)
    weight = torch.tensor(weights, dtype=torch.float32)
    active = target.ne(-100)
    if not active.any() or not torch.equal(active, weight.gt(0)):
        raise ValueError("Empty or inconsistent loss mask")
    positions = active.any(0).nonzero().flatten()
    device = next(model.parameters()).device
    logits = model(
        input_ids=torch.tensor(inputs, dtype=torch.long, device=device),
        attention_mask=torch.tensor(masks, dtype=torch.long, device=device),
        logits_to_keep=positions.to(device),
        use_cache=False,
    ).logits
    chosen = logits[active[:, positions].to(device)]
    nll = F.cross_entropy(chosen.float(), target[active].to(device), reduction="none")
    return nll, weight[active].to(device)


def learning_rate(config, update):
    """One-indexed linear warmup followed by cosine decay. Resume by absolute step."""
    warmup = config["warmup_steps"]
    if update <= warmup:
        return config["learning_rate"] * update / warmup
    fraction = (update - warmup) / (config["schedule_steps"] - warmup)
    floor = config["min_lr_ratio"]
    return config["learning_rate"] * (floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2)


def train_update(model, optimizer, rows, config, update, *, observe=None):
    """One group, one effective denominator, one clipping operation and one update."""
    model.train()
    rows = list(rows)
    mass = math.fsum(math.fsum(row["loss_weights"]) for row in rows)
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Invalid total target weight for optimizer group")
    lr = learning_rate(config, update)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    losses, padded = [], 0
    for batch in batches(rows, config["micro_batch_size"]):
        padded += len(batch) * max(len(row["input_ids"]) for row in batch)
        nll, weights = token_losses(model, batch)
        if observe is not None:
            observe(batch, nll.detach())
        loss = (nll * weights).sum() / mass
        loss.backward()
        losses.append(loss.detach())
    mean = torch.stack(losses).sum().item()
    if not math.isfinite(mean):
        raise ValueError("Non-finite training loss")
    norm = torch.nn.utils.clip_grad_norm_(
        (p for p in model.parameters() if p.requires_grad),
        config["max_grad_norm"],
        error_if_nonfinite=True,
    )
    optimizer.step()
    return {
        "update": update,
        "loss": mean,
        "lr": lr,
        "grad_norm": norm.item(),
        "weight_sum": mass,
        "turns": len(rows),
        "padded_tokens": padded,
        "forward_tokens": sum(len(r["input_ids"]) for r in rows),
        "labels": sum(len(r["labels"]) - r["labels"].count(-100) for r in rows),
    }


@torch.no_grad()
def validate(model, plan, micro_batch):
    """Score all assistant targets for both arms. Never pass filtered turns to the meter."""
    previous = model.training
    model.eval()
    meter = ValidationLosses(plan.validation)
    try:
        for index in plan.validation:
            turns = plan.read(index)
            scores = []
            for batch in batches(turns, micro_batch):
                nll, _ = token_losses(model, [training_example(t, "full") for t in batch])
                counts = [len(t["input_ids"]) - t["prompt_length"] for t in batch]
                scores.extend(part.tolist() for part in nll.split(counts))
            meter.add_dialogue(index, turns, scores)
        result = meter.result()
        if result["val_targets_sha256"] != plan.target_hash:
            raise ValueError("Validation target fingerprint mismatch")
        return result
    finally:
        model.train(previous)
