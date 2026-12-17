"""Single-device, multi-task gradient accumulation in the TRL bridge for the isolated training stack."""

from importlib.metadata import version
from math import isfinite
from statistics import fmean
from time import perf_counter

import torch
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.utils import use_adapter

from .grpo_loss import logprobs, turn_loss
from .grpo_metrics import enrich
from .grpo_protocol import GRPO, ROLLOUTS
from .grpo_rollout import advantage_by_source, collect_group, group_metrics
from .grpo_sampler import HFSampler


def orders_config(*, gradient_accumulation_steps=8, **kwargs):
    """Keep a generation batch at one task even when accumulating many tasks."""
    return GRPOConfig(
        per_device_train_batch_size=ROLLOUTS,
        num_generations=ROLLOUTS,
        steps_per_generation=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        temperature=GRPO.temperature,
        top_p=GRPO.top_p,
        top_k=0,
        max_completion_length=GRPO.max_tokens,
        scale_rewards="none",
        loss_type="dr_grpo",
        remove_unused_columns=False,
        **kwargs,
    )


def _unexpected_reward(**kwargs):
    raise RuntimeError("Only the orders environment can grade a completed episode")


class OrdersGRPOTrainer(GRPOTrainer):
    """TRL owns repeated indices, optimizer, scheduler, clipping and callbacks.

    Each microbatch consumes eight episodes of one task. Backpropagate each actual
    turn immediately, releasing its graph before constructing the next one.
    """

    def __init__(self, *, model, args, train_dataset, processing_class):
        if version("trl") != "1.20.0":
            raise ValueError("This bridge was tested with TRL 1.20.0")
        if (
            args.per_device_train_batch_size != ROLLOUTS
            or args.num_generations != ROLLOUTS
            or args.gradient_accumulation_steps < 1
            or args.scale_rewards != "none"
            or args.loss_type != "dr_grpo"
            or args.steps_per_generation != 1
            or args.num_iterations != 1
            or args.remove_unused_columns
            or args.use_vllm
            or args.temperature != GRPO.temperature
            or args.top_p != GRPO.top_p
            or args.top_k != 0
            or args.max_completion_length != GRPO.max_tokens
            or not isfinite(args.beta)
            or args.beta < 0
            or not 0 <= args.epsilon < 1
        ):
            raise ValueError(
                "Expected one fresh Standard AB group per microbatch with unscaled rewards"
            )
        if getattr(model, "active_adapters", None) != ["default"] or set(model.peft_config) != {
            "default"
        }:
            raise ValueError("Load a single trainable starting adapter as default")
        if model.peft_config["default"].lora_dropout != 0:
            raise ValueError("Dropout must be zero during sampling and rescoring")
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            reward_funcs=_unexpected_reward,
        )
        if self.accelerator.num_processes != 1:
            raise ValueError("Use one local device")
        if self.accelerator.gradient_accumulation_steps != 1:
            raise ValueError("Trainer handles accumulation. Disable Accelerate loss division.")
        trainable = [k for k, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in n or ".default." not in n for n in trainable):
            raise ValueError("Expected only the default LoRA parameters to be trainable")
        if self.beta and "ref" not in model.peft_config:
            raise ValueError("Missing starting adapter for the KL reference")
        self.group_reports = []
        self.step_reports = []
        self._window_indices = set()

    @property
    def advantage_summary(self):
        if self.paired:
            from .grpo_paired_metrics import summarize

            return summarize(self.group_reports)["by_band"]
        return advantage_by_source(self.group_reports)

    fixed_task_streams = False
    paired = False

    def rollout_seed(self):
        # collect_group also keys the stream by task id, attempt and turn.
        return (
            self.args.seed
            if self.fixed_task_streams or self.paired
            else self.args.seed + self.state.global_step
        )

    def sample_group(self, model, index):
        sampler = HFSampler(model, self.processing_class)
        if self.paired:
            from .grpo_paired_rollout import collect_paired

            return collect_paired(index, self.processing_class, sampler, seed=self.rollout_seed())
        return collect_group(index, self.processing_class, sampler, seed=self.rollout_seed())

    def training_step(self, model, inputs, num_items_in_batch=None):
        indices = [item["rl_index"] for item in inputs]
        if len(indices) != ROLLOUTS or len(set(indices)) != 1:
            raise ValueError("Do not mix training tasks in an advantage group")
        # Transformers supplies the number actually fetched, including a short tail.
        window = self.current_gradient_accumulation_steps
        if not 1 <= window <= self.args.gradient_accumulation_steps:
            raise ValueError("Invalid accumulation window size")
        if indices[0] in self._window_indices:
            raise ValueError("Repeated RL index in an accumulation window")
        policy = self.accelerator.unwrap_model(model)
        if policy.active_adapters != ["default"]:
            raise ValueError("Unexpected active adapter")
        model.train()
        started = perf_counter()
        group = self.sample_group(policy, indices[0])
        elapsed = perf_counter() - started
        if self.paired:
            from .grpo_paired_metrics import BRANCHES, record

            metrics = record(group, indices[0])
            total = torch.zeros((), device=self.accelerator.device)
            for episodes, name in zip(group, BRANCHES, strict=True):
                branch = metrics["branches"][name]
                term = self._accumulate(model, policy, episodes, window, branch, branch["weight"])
                branch["loss_contribution"] = term.item()
                total += term
        else:
            metrics = {**group_metrics(group), **enrich(group), "rl_index": indices[0]}
            total = self._accumulate(model, policy, group, window, metrics, 1.0)
        metrics.update(
            step=self.state.global_step + 1,
            loss_contribution=sum(b["loss_contribution"] for b in metrics["branches"].values())
            if self.paired
            else total.item(),
            rollout_seconds=elapsed,
            rollout_and_backward_seconds=perf_counter() - started,
        )
        self.group_reports.append(metrics)
        self._window_indices.add(indices[0])
        if len(self._window_indices) == window:
            self._report_window(window)
            self._window_indices.clear()
        self._step += 1
        return total

    def _accumulate(self, model, policy, group, window, metrics, weight):
        # A tied branch contributes exactly zero, including no KL-only update.
        # Do not zero gradients accumulated by earlier tasks in the same window.
        if metrics["source"] == "constant":
            total = torch.zeros((), device=self.accelerator.device)
            metrics.update(
                max_logprob_drift=None,
                max_reference_shift=None,
                scored_tokens=0,
                sampled_kl=None,
                drift_rmse=None,
                outside_clip=0,
            )
            return total
        return self._backward_group(model, policy, group, window, metrics, weight=weight)

    def _report_window(self, count):
        rows = self.group_reports[-count:]
        if self.paired:
            from .grpo_paired_metrics import window_summary

            self.step_reports.append(window_summary(rows))
            return
        active = [r for r in rows if r["source"] != "constant"]
        self.step_reports.append(
            {
                "step": rows[-1]["step"],
                "groups": count,
                "rollouts": count * ROLLOUTS,
                "active_groups": len(active),
                "advantage_by_source": advantage_by_source(rows),
                "mean_reward": fmean(r["mean_reward"] for r in rows),
                "mean_cost": fmean(r["mean_cost"] for r in rows),
                "max_logprob_drift": max((r["max_logprob_drift"] for r in active), default=None),
                "max_reference_shift": max((r["max_reference_shift"] for r in active), default=None)
                if self.beta
                else None,
                "loss": sum(r["loss_contribution"] for r in rows),
                **{
                    k: sum(r[k] for r in rows)
                    for k in (
                        "turns",
                        "generated_tokens",
                        "successes",
                        "receipts",
                        "direct_submissions",
                        "refusals",
                        "valid_refusals",
                        "format_errors",
                        "truncations",
                        "rescue",
                        "rollout_seconds",
                        "rollout_and_backward_seconds",
                    )
                },
            }
        )

    def _backward_group(self, model, policy, group, window, metrics, *, weight=1.0):
        total = torch.zeros((), device=self.accelerator.device)
        drift = torch.zeros_like(total)
        reference_shift = torch.zeros_like(total)
        scored = 0
        squares = torch.zeros_like(total)
        kl_sum = torch.zeros_like(total)
        outside = torch.zeros((), dtype=torch.long, device=total.device)
        # Switch once per task. Only detached, selected reference scores survive.
        references = {}
        if self.beta:
            with torch.no_grad(), use_adapter(policy, adapter_name="ref"):
                for i, episode in enumerate(group):
                    for j, turn in enumerate(episode.turns):
                        references[i, j] = logprobs(model, turn.request, turn.sample)
        for i, episode in enumerate(group):
            if episode.advantage == 0 and not self.beta:
                continue
            for j, turn in enumerate(episode.turns):
                req, sample = turn.request, turn.sample
                ref = references.get((i, j))
                current = logprobs(model, req, sample)
                loss = turn_loss(
                    current,
                    sample,
                    episode.advantage,
                    episode_tokens=episode.generated,
                    group_size=len(group),
                    reference=ref,
                    beta=self.beta,
                    epsilon=self.args.epsilon,
                )
                with torch.no_grad():
                    old = current.new_tensor(sample.logprobs)
                    drift = torch.maximum(drift, (current - old).abs().max())
                    delta = current - old
                    scored += delta.numel()
                    squares += delta.square().sum()
                    outside += ((delta.exp() - 1).abs() > self.args.epsilon).sum()
                    if ref is not None:
                        diff = ref - current
                        kl_sum += (torch.expm1(diff) - diff).sum()
                        reference_shift = torch.maximum(
                            reference_shift, (current - ref).abs().max()
                        )
                # This overridden training_step bypasses Trainer's usual division.
                # Average over all scheduled tasks once, including zero-signal tasks.
                loss = loss * weight / window
                self.accelerator.backward(loss)
                total += loss.detach()
        metrics.update(
            scored_tokens=scored,
            outside_clip=outside.item(),
            sampled_kl=kl_sum.item() / scored if self.beta else None,
            drift_rmse=(squares.item() / scored) ** 0.5,
            max_logprob_drift=drift.item(),
            max_reference_shift=reference_shift.item() if self.beta else None,
        )
        return total
