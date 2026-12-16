"""Two on-policy CPU updates with a tiny random LoRA policy and scripted tools.

A toy controller samples one token twice. Their parity chooses a rule. It tests
the trainer plumbing only. For exact Qwen tool histories use check_grpo_rollouts.
"""

import json
import os
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ACCELERATE_USE_CPU"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from skepticrl import make, run_policy
from skepticrl.training.grpo_adapter import attach_starting_adapter
from skepticrl.training.grpo_loss import logprobs, turn_loss
from skepticrl.training.grpo_protocol import ROLLOUTS
from skepticrl.training.grpo_rollout import Episode, Request, Turn, _row, advantages
from skepticrl.training.grpo_sampler import HFSampler
from skepticrl.training.grpo_trainer import OrdersGRPOTrainer, orders_config
from skepticrl.training.sampling import plan_cases


def _params(model, adapter):
    return torch.cat(
        [
            p.detach().flatten()
            for name, p in model.named_parameters()
            if "lora_" in name and f".{adapter}." in name
        ]
    )


class _Probe(OrdersGRPOTrainer):
    def sample_group(self, model, index):
        current = _params(model, "default")
        if len(self.snapshots) == self.state.global_step:
            self.snapshots.append(current)
        elif not torch.equal(self.snapshots[-1], current):
            raise RuntimeError("Adapter updated inside an accumulation window")
        sampler = HFSampler(model, self.processing_class)
        case = plan_cases("rl", 1, offset=index)[0]
        seeds = [100 * index + i for i in range(ROLLOUTS)]
        first = [Request((17, 9), 1, s) for s in seeds]
        a = sampler(first)
        # An external observation and a changed prefix separate the two decisions.
        second = [Request((8, *v.token_ids, 6), 1, s + 50) for v, s in zip(a, seeds, strict=True)]
        b = sampler(second)
        rows, histories = [], []
        for x, y, r1, r2 in zip(a, b, first, second, strict=True):
            env = make(**case.options)
            public = env.reset()
            route = "verify" if (x.token_ids[0] + y.token_ids[0]) % 2 else "direct"
            # Force a tied task at the end, after the policy has diverged from ref.
            # It must leave the preceding task's gradient untouched even with KL.
            final = run_policy(env, "direct" if index == 9 else route)
            rows.append(_row(env, public, {"final": final, "format_errors": 0, "truncations": 0}))
            histories.append((Turn(r1, x), Turn(r2, y)))
        adv = advantages([r["reward"] for r in rows])
        group = tuple(Episode(*parts) for parts in zip(histories, rows, adv, strict=True))
        self.window.append(group)
        return group

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        if len(self.window) == self.current_gradient_accumulation_steps:
            self.step_reports[-1]["gradient_relative_error"] = self.check_gradient(model)
            self.window.clear()
        return loss

    def check_gradient(self, model):
        """Differentiate one whole window at once, independently of Trainer and Accelerate."""
        terms = []
        for group in self.window:
            if not any(e.advantage for e in group):
                continue
            for episode in group:
                for turn in episode.turns:
                    req, sample = turn.request, turn.sample
                    terms.append(
                        turn_loss(
                            logprobs(model, req, sample),
                            sample,
                            episode.advantage,
                            episode_tokens=episode.generated,
                            group_size=len(group),
                            reference=logprobs(self.frozen, req, sample),
                            beta=self.beta,
                            epsilon=self.args.epsilon,
                        )
                    )
        params = [p for p in model.parameters() if p.requires_grad]
        expected = torch.autograd.grad(torch.stack(terms).sum() / len(self.window), params)
        expected = torch.cat([g.flatten() for g in expected])
        actual = torch.cat([p.grad.flatten() for p in params])
        error = ((actual - expected).norm() / expected.norm()).item()
        if not error < 1e-4:
            raise RuntimeError(f"Accumulated gradient relative error {error}")
        return error


def tiny_policy():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    vocab = {str(i): i for i in range(64)}
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="3")),
        pad_token="0",
        bos_token="1",
        eos_token="2",
        unk_token="3",
    )
    base = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    clean = deepcopy(base)
    model = get_peft_model(
        base,
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    # Begin with a nonzero adapter so using the bare base as reference would fail.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)
    return model, tok, clean


def main():
    model, tok, clean = tiny_policy()
    init = _params(model, "default")
    with TemporaryDirectory() as tmp:
        frozen = deepcopy(model).eval().requires_grad_(False)
        cfg = orders_config(
            output_dir=tmp,
            use_cpu=True,
            bf16=False,
            fp16=False,
            report_to="none",
            save_strategy="no",
            disable_tqdm=True,
            activation_checkpointing=False,
            max_steps=2,
            learning_rate=1e-3,
            beta=0.02,
            shuffle_dataset=False,
        )
        trainer = _Probe(
            model=model,
            processing_class=tok,
            args=cfg,
            train_dataset=Dataset.from_dict({"rl_index": list(range(10))}),
        )
        trainer.snapshots = []
        trainer.frozen = frozen
        trainer.window = []
        with redirect_stdout(sys.stderr):
            trainer.train()
        trainer.snapshots.append(_params(model, "default"))
        deltas = [
            (b - a).abs().max().item() for a, b in zip(trainer.snapshots, trainer.snapshots[1:])
        ]
        steps = trainer.step_reports
        dest = Path(tmp) / "adapter"
        model.save_pretrained(dest, selected_adapters=["default"], save_embedding_layers=False)
        reloaded = attach_starting_adapter(clean, dest)
        if not torch.equal(_params(reloaded, "default"), trainer.snapshots[-1]):
            raise RuntimeError("Adapter changed on save/reload")
        if (
            trainer.state.global_step != 2
            or [s["groups"] for s in steps] != [8, 2]
            or len(trainer.group_reports) != 10
            or trainer.group_reports[-1]["source"] != "constant"
            or trainer.group_reports[-1]["max_reference_shift"] is not None
            or steps[1]["active_groups"] != 1
            or not torch.equal(init, _params(model, "ref"))
            or not all(0 < d < float("inf") for d in deltas)
            or not all(s["max_logprob_drift"] < 1e-5 for s in steps)
            or steps[0]["max_reference_shift"] != 0
            or steps[1]["max_reference_shift"] <= 0
        ):
            raise RuntimeError("Unexpected sampled scores, reference or adapter updates")
        print(
            json.dumps(
                {
                    "probe": "tiny-two-token-controller",
                    "steps": steps,
                    "advantage_by_source": trainer.advantage_summary,
                    "adapter_reload": True,
                    "adapter_max_abs_changes": deltas,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
