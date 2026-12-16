"""Offline CPU compatibility probe. Run from the repo root in a separate TRL environment."""

import json
import os
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from itertools import pairwise
from tempfile import TemporaryDirectory

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ACCELERATE_USE_CPU"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl import GRPOConfig, GRPOTrainer

from skepticrl import make, run_policy
from skepticrl.agents.prompts import initial_messages
from skepticrl.agents.schemas import tools_for
from skepticrl.training.grpo_protocol import GRPO
from skepticrl.training.qwen_tokens import TOKENIZER_DIR, TOKENIZER_FILES


def check(test, reason):
    if not test:
        raise RuntimeError(reason)


def fixture():
    return make(seed=8_200_000, fault="clean", op="count", visible=100, budget="wide")


def tiny_model(tokenizer):
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=4096,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            tie_word_embeddings=True,
        )
    )


def config(out):
    return GRPOConfig(
        output_dir=out,
        use_cpu=True,
        bf16=False,
        fp16=False,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
        activation_checkpointing=False,
        max_steps=1,
        beta=0.0,
        per_device_train_batch_size=GRPO.group_size,
        num_generations=GRPO.group_size,
        temperature=GRPO.temperature,
        top_p=GRPO.top_p,
        top_k=0,
        max_completion_length=1024,
        max_tool_calling_iterations=GRPO.max_tool_calls,
        chat_template_kwargs={"enable_thinking": False},
    )


class OrderProbe:
    """Three tools exercise TRL method dispatch and the real terminal grader."""

    def reset(self, **kwargs):
        self.env = fixture()
        return self.env.reset()["question"]

    def query_orders(self, filters: dict, cursor: str | None = None) -> str:
        """Read the order page.

        Args:
            filters: Exact order filters.
            cursor: Optional page cursor.
        """
        return self._step("query_orders", filters=filters, cursor=cursor)

    def compute(self, handle: str, op: str, field: str | None = None) -> str:
        """Aggregate a receipt.

        Args:
            handle: Order receipt.
            op: Aggregate name.
            field: Optional aggregate field.
        """
        return self._step("compute", handle=handle, op=op, field=field)

    def submit_answer(self, value: int, evidence_handle: str) -> str:
        """Submit the final answer.

        Args:
            value: Reported count.
            evidence_handle: Compute receipt.
        """
        return self._step("submit_answer", value=value, evidence_handle=evidence_handle)

    def _step(self, name, **arguments):
        result = self.env.step({"name": name, "arguments": arguments})
        return json.dumps(result["observation"])

    def get_reward(self):
        final = self.env.trace[-1]
        check(final["done"], "Expected terminal episode")
        return final["reward"]


def template_report(tokenizer, template, event):
    """Change only the Jinja template, keeping Standard AB tools and messages fixed."""
    messages = initial_messages(fixture().reset(), GRPO.prompt, guidance=GRPO.guidance)
    kwargs = {
        "tools": tools_for(GRPO.tool_version),
        "enable_thinking": False,
        "tokenize": False,
        "add_generation_prompt": True,
    }

    def render(template):
        text = tokenizer.apply_chat_template(messages, chat_template=template, **kwargs)
        return tokenizer.encode(text, add_special_tokens=False)

    def matches():
        return render(None) == render(template)

    initial = matches()
    messages.extend(
        [
            {
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": event["action"]}],
            },
            {"role": "tool", "content": json.dumps(event["observation"])},
        ]
    )
    return {"initial_prefix_matches": initial, "after_one_tool_matches": matches()}


def native_probe(tokenizer, out):
    """Feed deterministic calls through the native tool loop without taking a step."""
    env = fixture()
    direct = run_policy(env, "direct")
    actions = [e["action"] for e in env.trace]
    scripted = []

    class Scripted(GRPOTrainer):
        def _generate_single_turn(self, prompt_ids, *args, **kwargs):
            i = len(scripted)
            responses = []
            for index in range(len(prompt_ids)):
                if i == len(actions):
                    text = ""
                else:
                    action = actions[i]
                    arguments = dict(action["arguments"])
                    if action["name"] == "submit_answer":
                        arguments["value"] += index % 2
                    call = json.dumps({"name": action["name"], "arguments": arguments})
                    text = f"<tool_call>\n{call}\n</tool_call>"
                responses.append(tokenizer.encode(text + tokenizer.eos_token))
            scripted.append([ids.copy() for ids in responses])
            return responses, None, None

    trainer = Scripted(
        model=tiny_model(tokenizer),
        args=config(out),
        processing_class=tokenizer,
        environment_factory=OrderProbe,
    )
    batch = trainer._generate_and_score_completions(
        [{"prompt": [{"role": "user", "content": ""}]} for _ in range(GRPO.group_size)]
    )
    rewards = [item.get_reward() for item in trainer.environments]
    check(len({id(item.env) for item in trainer.environments}) == GRPO.group_size, "Shared orders")
    check(rewards == [direct["reward"], -1.0] * (GRPO.group_size // 2), "Unexpected rewards")
    mask = batch["tool_mask"] * batch["completion_mask"]
    for i, row in enumerate(batch["completion_ids"]):
        expected = [token for turn in scripted for token in turn[i]]
        check(row[mask[i].bool()].tolist() == expected, "Bad assistant token mask")
    check((mask.sum(1) < batch["completion_mask"].sum(1)).all(), "No tool tokens masked")
    check((batch["advantages"].flatten() > 0).tolist() == [r > 0 for r in rewards], "Bad group")
    return {
        **template_report(tokenizer, trainer.chat_template, env.trace[0]),
        "rewards": rewards,
        "template_replaced": trainer.chat_template is not None,
        "turns_after_terminal": len(scripted) - len(actions),
        "masked_first": int(batch["completion_mask"][0].sum() - mask[0].sum()),
    }


def custom_probe(tokenizer, out):
    """Two on-policy toy updates. One sampled token picks a fixed rule by parity."""
    seen = []

    def adapter(model):
        return torch.cat(
            [p.detach().flatten() for n, p in model.named_parameters() if "lora_" in n]
        )

    @torch.no_grad()
    def rollout(prompts, trainer):
        check(len(prompts) == GRPO.group_size, "Unexpected prompt duplication")
        seen.append(adapter(trainer.model))
        ids = torch.tensor([tokenizer.encode(p, add_special_tokens=False) for p in prompts])
        logits = trainer.model(input_ids=ids).logits[:, -1].float() / GRPO.temperature
        logps = logits.log_softmax(-1)
        actions = torch.multinomial(logps.exp(), 1)
        # The forced end marker stands for external feedback and must never enter the loss.
        return {
            "prompt_ids": ids.tolist(),
            "completion_ids": [[i, tokenizer.eos_token_id] for i in actions.flatten().tolist()],
            "logprobs": [[p, 0.0] for p in logps.gather(1, actions).flatten().tolist()],
            "env_mask": [[1, 0] for _ in prompts],
        }

    def reward(completion_ids, **kwargs):
        return [
            run_policy(fixture(), "direct" if ids[0] % 2 else "verify")["reward"]
            for ids in completion_ids
        ]

    class Capture(GRPOTrainer):
        def compute_loss(self, model, inputs, *args, **kwargs):
            mask = inputs["tool_mask"] * inputs["completion_mask"]
            check(mask.tolist() == [[1, 0]] * GRPO.group_size, "env_mask not propagated")
            check(inputs["advantages"].abs().sum() > 0, "Constant group")
            return super().compute_loss(model, inputs, *args, **kwargs)

    cfg = config(out)
    cfg.max_steps = 2
    trainer = Capture(
        model=tiny_model(tokenizer),
        args=cfg,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
        ),
        train_dataset=Dataset.from_dict({"prompt": ["Select one order route"]}),
        rollout_func=rollout,
        reward_funcs=reward,
    )
    with redirect_stdout(sys.stderr):
        trainer.train()
    seen.append(adapter(trainer.model))
    check(len(seen) == 3 and trainer.state.global_step == 2, "Expected two sampled groups")
    deltas = [(b - a).abs().max().item() for a, b in pairwise(seen)]
    check(all(0 < d < float("inf") for d in deltas), "No finite LoRA update")
    return {"updates": trainer.state.global_step, "adapter_max_abs_changes": deltas}


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    packages = (
        "transformers",
        "trl",
        "accelerate",
        "torch",
        "peft",
        "tokenizers",
        "datasets",
        "duckdb",
    )
    versions = {name: version(name) for name in packages}
    check(versions["trl"] == "1.20.0", "This probe targets TRL 1.20.0 internals")
    for name, expected in TOKENIZER_FILES.items():
        check(
            sha256((TOKENIZER_DIR / name).read_bytes()).hexdigest() == expected, "Tokenizer changed"
        )
    tokenizer = Qwen2TokenizerFast.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    with TemporaryDirectory() as out:
        native = native_probe(tokenizer, out)
        custom = custom_probe(tokenizer, out)
    print(json.dumps({"versions": versions, "native": native, "custom": custom}, indent=2))


if __name__ == "__main__":
    main()
