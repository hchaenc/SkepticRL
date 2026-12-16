"""Starting policy shared by the Full runtime probe and GRPO."""


def attach_starting_adapter(base, path):
    """Load a staged SFT adapter for both the numerical gate and subsequent training.

    Use FP32 LoRA master weights. Loading the tensors into a BF16 module before
    upcasting can round them, so populate the trainable module after injection.
    """
    import torch
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from safetensors.torch import load_file

    config = LoraConfig.from_pretrained(str(path), local_files_only=True)
    config.inference_mode = False
    model = get_peft_model(base, config, adapter_name="default", autocast_adapter_dtype=True)
    expected = load_file(str(path / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, dict(expected), adapter_name="default")
    active = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if (
        model.active_adapters != ["default"]
        or not trainable
        or any("lora_" not in name for name in trainable)
        or not expected
        or active.keys() != expected.keys()
        or any(
            v.dtype != torch.float32 or not torch.equal(v.detach().cpu(), expected[k])
            for k, v in active.items()
        )
    ):
        raise ValueError("Trainable LoRA does not reproduce the starting adapter")
    return model


def training_tokenizer():
    """Require original files and all 16 probe inputs in either HF runtime."""
    # Test the candidate stack's rendering without relaxing the evaluation runtime lock.
    from transformers import Qwen2TokenizerFast

    from . import probe_reference
    from .corpus import _digests
    from .qwen_tokens import EOS, TOKENIZER_DIR, TOKENIZER_FILES

    if _digests(TOKENIZER_DIR, TOKENIZER_FILES) != TOKENIZER_FILES:
        raise ValueError("Qwen tokenizer checksum mismatch")
    tokenizer = Qwen2TokenizerFast.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    inputs = probe_reference._inputs(tokenizer)
    if (
        tokenizer.eos_token_id != EOS
        or probe_reference._probe_hash(inputs) != probe_reference.PROBES_SHA256
    ):
        raise ValueError("Candidate tokenizer does not reproduce the frozen probes")
    return tokenizer
