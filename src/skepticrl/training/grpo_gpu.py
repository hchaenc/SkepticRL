"""One fresh on-policy pass in the pinned single-device TRL stack."""

import math
from pathlib import Path
from time import perf_counter

import torch
from datasets import Dataset
from peft import get_peft_model_state_dict
from transformers import TrainerCallback

from ..agents.loop import run_agent
from ..benchmark.store import encode
from ..env import make
from ..evaluation.exploration import _receipt
from ..models.hf_behavior import decode_completion, prompt_ids
from . import grpo_alarms as alarms
from . import grpo_continuous as continuous
from . import grpo_monitor as monitor
from . import grpo_paired as paired
from . import grpo_paired_metrics as paired_metrics
from . import grpo_pilot as spec
from .grpo_adapter import attach_starting_adapter
from .grpo_metrics import summarize
from .grpo_panel import collect_panel
from .grpo_preflight import load_verified_full
from .grpo_protocol import GRPO
from .grpo_rollout import Request, _row
from .grpo_sampler import HFSampler
from .grpo_trainer import OrdersGRPOTrainer, orders_config
from .sampling import plan_cases


def weights(model, name="default"):
    state = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
    return spec.tensor_digest(state)


def _log(root, kind, row):
    with (root / "progress.jsonl").open("ab") as f:
        f.write(encode({"event": kind, **row}) + b"\n")


class GreedyControl:
    """Use the same HF forward and KV path as rollouts without sampling noise."""

    def __init__(self, model, tokenizer):
        self.sampler = HFSampler(model, tokenizer)
        self.tokenizer = tokenizer

    def generate(self, messages, tools, *, max_tokens, seed):
        prefix = tuple(prompt_ids(self.tokenizer, messages, tools))
        req = Request(prefix, max_tokens, seed)
        (sample,) = self.sampler([req], greedy=True)
        return decode_completion(self.tokenizer, list(sample.token_ids), len(prefix), max_tokens)


def _controls(model, tokenizer, indices, phase):
    """A small, matched greedy check on disjoint RL indices. No updates or teacher labels."""
    if not indices:
        return []
    model.eval()
    backend = GreedyControl(model, tokenizer)
    rows = []
    for index in indices:
        env = make(**plan_cases("rl", 1, offset=index)[0].options)
        public = env.reset()
        result = run_agent(
            env,
            backend,
            GRPO.prompt,
            seed=spec.SEED,
            max_tokens=GRPO.max_tokens,
            format_retries=GRPO.format_retries,
            guidance=GRPO.guidance,
            tool_version=GRPO.tool_version,
        )
        row = _row(env, public, result)
        rows.append(
            {
                "rl_index": index,
                "checked": _receipt(row),
                **{
                    key: row[key]
                    for key in (
                        "risk",
                        "fault",
                        "success",
                        "reward",
                        "cost",
                        "outcome",
                        "abstained",
                        "format_errors",
                        "truncations",
                    )
                },
            }
        )
        print(f"Greedy controls · {phase} {len(rows)}/{len(indices)}", flush=True)
    return rows


def _measure(model, tokenizer, panels, phase, root):
    """Run greedy checks between windows without consuming training samples."""
    spec.require(model.active_adapters == ["default"], "Monitor requires the policy adapter")
    training = model.training
    fingerprint = weights(model)
    print(f"Checking fixed Train panel · {phase}", flush=True)
    try:
        model.eval()
        rows = collect_panel(GreedyControl(model, tokenizer), tokenizer, phase)
    finally:
        model.train(training)
    spec.require(
        model.active_adapters == ["default"] and weights(model) == fingerprint,
        "Monitor changed policy",
    )
    stats = monitor.counts(rows)
    panels[phase] = {"policy_sha256": fingerprint, "rows": rows}
    _log(root, "monitor", {"phase": phase, "policy_sha256": fingerprint, "counts": stats})
    print(
        f"Panel {phase} · 1% checked {stats['low_checks']}/64 · 80% checked {stats['high_checks']}/64 · "
        f"valid refusal {stats['valid_refusals']}/16 · format errors {stats['format_cases']}/160",
        flush=True,
    )
    return stats


def _probe(model, tokenizer, curves, phase, sha, root):
    spec.require(model.active_adapters == ["default"], "Probe requires the policy adapter")
    training = model.training
    rows = continuous.collect(model, tokenizer)
    spec.require(
        model.active_adapters == ["default"]
        and weights(model) == sha
        and model.training == training,
        "Probe changed policy or training mode",
    )
    stats = continuous.summarize(rows)
    curves[phase] = {"policy_sha256": sha, "rows": rows}
    _log(root, "continuous", {"phase": phase, "policy_sha256": sha, **stats})
    print(
        f"Train probe {phase} · conditional P(check) · 1% {stats['low']['p_check']:.3%} · "
        f"80% {stats['high']['p_check']:.3%} · gap {stats['delta_p_check'] * 100:+.3f} pp",
        flush=True,
    )
    return stats


class _Observer(TrainerCallback):
    """Track real optimizer boundaries, including empty-signal windows."""

    def __init__(self, trainer, root, panels, curves):
        self.curves = curves
        self.panels = panels
        self.monitor_seconds = 0.0
        self.stop_step = None
        self.trainer = trainer
        self.root = root
        self.previous = spec.FULL_TENSORS

    def on_step_begin(self, args, state, control, model, **kwargs):
        self.began = perf_counter()
        current = weights(model)
        spec.require(current == self.previous, "Optimizer and next rollout weights differ")
        self.trainer.sampling_hash = current

    def on_step_end(self, args, state, control, model, **kwargs):
        trainer = self.trainer
        step = trainer.step_reports[-1]
        spec.require(step["step"] == state.global_step, "Unexpected optimizer boundary")
        current = weights(model)
        reference = weights(model, "ref")
        spec.require(reference == spec.FULL_TENSORS, "Frozen Full reference changed")
        spec.require(
            not trainer.accelerator.optimizer_step_was_skipped, "Optimizer skipped an update"
        )
        rows = trainer.group_reports[-step["groups"] :]
        step.update(
            elapsed_seconds=perf_counter() - self.began,
            policy_sha256=current,
            reference_sha256=reference,
            adapter_changed=current != self.previous,
            **({} if trainer.paired else spec.score_metrics(rows)),
        )
        self.previous = current
        reward = (step["weighted"] if trainer.paired else step)["mean_reward"]
        _log(self.root, "step", step)
        print(
            f"Update {state.global_step}/{state.max_steps} · active {step['active_groups']}/{step['groups']} · "
            f"reward {reward:.4f} · grad {step['grad_norm']:.5g} · changed {step['adapter_changed']} · "
            f"KL {step['sampled_kl']} · outside clip {step['outside_clip_fraction']} · {step['elapsed_seconds']:.1f}s",
            flush=True,
        )
        if self.panels:
            start = perf_counter()
            stats = _probe(
                model,
                trainer.processing_class,
                self.curves,
                f"step_{state.global_step}",
                current,
                self.root,
            )
            issues = []
            if trainer.fixed_task_streams:
                signal = step["by_band"] if trainer.paired else alarms.summarize(rows)
                before = continuous.summarize(self.curves["before"]["rows"])
                issues = alarms.reasons(before, stats, signal)
                _log(
                    self.root,
                    "paired_review" if trainer.paired else "short_review",
                    {"step": state.global_step, "signal": signal, "reasons": issues},
                )
                low = signal["low"]
                print(
                    f"Low direct {low['direct_submissions']}/{low['rollouts']} · "
                    f"log odds vs Full · 1% {stats['low']['log_odds'] - before['low']['log_odds']:+.3f} · "
                    f"80% {stats['high']['log_odds'] - before['high']['log_odds']:+.3f} · "
                    f"gap {stats['delta_log_odds'] - before['delta_log_odds']:+.3f}",
                    flush=True,
                )
            elif state.global_step == monitor.MIDPOINT:
                current_stats = _measure(
                    model, trainer.processing_class, self.panels, "mid", self.root
                )
                issues = monitor.reasons(
                    monitor.counts(self.panels["before"]["rows"]), current_stats
                )
            self.monitor_seconds += perf_counter() - start
            if issues:
                self.stop_step = state.global_step
                control.should_training_stop = True
                print(
                    f"HOLD · stopping after update {state.global_step} · {', '.join(issues)}",
                    flush=True,
                )
        return control


class PilotTrainer(OrdersGRPOTrainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        result = super().training_step(model, inputs, num_items_in_batch)
        row = self.group_reports[-1]
        row["policy_sha256"] = self.sampling_hash
        if self.fixed_task_streams:
            row["rollout_seed"] = self.rollout_seed()
        _log(self.root, "group", row)
        if self.paired:
            description = " · ".join(
                f"{key} {b['source']} · successes {b['successes']}/4 · checks {b['receipts']}/4"
                for key, b in row["branches"].items()
            )
        else:
            description = (
                f"{row['source']} · successes {row['successes']}/8 · checks {row['receipts']}/8"
            )
        print(
            f"Task {len(self.group_reports)}/{len(self.train_dataset)} · RL {row['rl_index']} · "
            f"{description} · "
            f"{row['rollout_and_backward_seconds']:.1f}s",
            flush=True,
        )
        return result

    def _clip_grad_norm(self, model):
        # Transformers 5.27 returns the norm before clipping, before optimizer.step.
        norm = super()._clip_grad_norm(model)
        spec.require(math.isfinite(float(norm)), "Non-finite gradient norm")
        self.step_reports[-1]["grad_norm"] = float(norm)
        return norm


def _train(model, tokenizer, plan, root, panels, curves):
    # The loaded backbone is BF16 on the GPU. Keep the preflight precision path,
    # including FP32 LoRA matmuls, without extra autocast on the trainer side.
    args = orders_config(
        output_dir=str(root / "trainer"),
        use_cpu=next(model.parameters()).device.type == "cpu",
        bf16=False,
        fp16=False,
        max_steps=len(plan["windows"]),
        learning_rate=plan["learning_rate"],
        optim=plan["optimizer"],
        lr_scheduler_type=plan["schedule"],
        weight_decay=plan.get("weight_decay", 0.0),
        warmup_steps=plan.get("warmup_steps", 0),
        max_grad_norm=plan["max_grad_norm"],
        beta=plan["beta"],
        epsilon=plan["epsilon"],
        shuffle_dataset=False,
        seed=plan["seed"],
        gradient_accumulation_steps=max(plan["windows"]),
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        logging_strategy="no",
        dataloader_num_workers=0,
        dataloader_drop_last=False,
    )
    trainer = PilotTrainer(
        model=model,
        processing_class=tokenizer,
        args=args,
        train_dataset=Dataset.from_dict({"rl_index": plan["indices"]}),
    )
    trainer.root = root
    trainer.paired = plan["mode"] == "paired"
    trainer.fixed_task_streams = plan["mode"] in ("short", "paired")
    if next(model.parameters()).device.type == "cuda":
        from . import probe_reference

        rendered = probe_reference._inputs(trainer.processing_class)
        spec.require(
            probe_reference._probe_hash(rendered) == probe_reference.PROBES_SHA256,
            "Trainer changed the Qwen tool-call template",
        )
    spec.require(trainer.accelerator.mixed_precision == "no", "Disable additional mixed precision")
    spec.require(weights(model, "ref") == spec.FULL_TENSORS, "Wrong reference at initialization")
    observer = _Observer(trainer, root, panels, curves)
    trainer.add_callback(observer)
    start = perf_counter()
    trainer.train()
    seconds = perf_counter() - start - observer.monitor_seconds
    expected = observer.stop_step or len(plan["windows"])
    spec.require(trainer.state.global_step == expected, "Incomplete training")
    return trainer.group_reports, trainer.step_reports, seconds


def _reload(model, path):
    """Unload both adapters without merging, inject only the exported policy and compare."""
    original = weights(model)
    model.save_pretrained(
        path, selected_adapters=["default"], save_embedding_layers=False, safe_serialization=True
    )
    # PEFT also writes an autogenerated model card. Keep the private export to two files.
    (path / "README.md").unlink(missing_ok=True)
    bare = model.unload()
    reloaded = attach_starting_adapter(bare, path)
    spec.require(weights(reloaded) == original, "Saved LoRA changed after unloading and reloading")
    return reloaded


def run(mode: str, bundle: Path, root: Path, smoke: Path | None, *, arm=None):
    plan = spec.plan(mode, arm=arm)
    spec.require(not root.exists(), "Choose a fresh output directory")
    if mode in ("pilot", "short", "paired"):
        spec.require(smoke is not None, "Pilot requires --smoke")
        spec.verify_smoke(smoke)
    else:
        spec.require(smoke is None, "Smoke starts from the original Full adapter")
    root.mkdir(parents=True, mode=0o700)
    (root / "plan.json").write_bytes(encode(plan) + b"\n")
    started = perf_counter()
    print("Rechecking the original Full adapter in the training process", flush=True)
    model, tokenizer, preflight = load_verified_full(bundle)
    (root / "preflight.json").write_bytes(encode(preflight) + b"\n")
    smoke_hash = spec.verify_smoke(smoke, preflight) if smoke else None
    spec.require(weights(model) == spec.FULL_TENSORS, "Wrong initial tensors")
    print(
        f"Full preflight passed · {mode} · {len(plan['indices'])} tasks · {plan['rollouts']} attempts",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    indices = plan["control_indices"]
    controls = {}
    panels = {}
    curves = {}
    review = None
    if plan["monitor"]:
        _probe(model, tokenizer, curves, "before", spec.FULL_TENSORS, root)
        _measure(model, tokenizer, panels, "before", root)
    if indices:
        controls["before"] = _controls(model, tokenizer, indices, "before")
    rows, steps, seconds = _train(model, tokenizer, plan, root, panels, curves)
    model = _reload(model, root / "adapter")
    if plan["monitor"]:
        _probe(model, tokenizer, curves, "after", weights(model), root)
        _measure(model, tokenizer, panels, "after", root)
    if mode == "paired":
        review = paired.review(panels, curves, rows, steps, weights(model))
    elif mode == "short":
        review = spec.short_review(panels, curves, rows, steps, weights(model))
    elif indices:
        review = monitor.review(
            panels,
            initial=spec.FULL_TENSORS,
            steps=steps,
            final=weights(model),
            planned_steps=len(plan["windows"]),
        )
        review["continuous"] = spec.trajectory(curves, steps, weights(model))
        controls["after"] = _controls(model, tokenizer, indices, "after")
    report = {
        "mode": mode,
        "plan": plan,
        "preflight": preflight,
        "smoke_sha256": smoke_hash,
        "groups": rows,
        "steps": steps,
        "controls": controls,
        "panels": panels,
        "monitor": review,
        "paired": spec.paired_controls(controls),
        "summary": paired_metrics.summarize(rows) if mode == "paired" else summarize(rows),
        "reloaded_sha256": weights(model),
        "elapsed_seconds": perf_counter() - started,
        "training_seconds": seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    if curves:
        report["continuous"] = curves
    spec.finish(root, report)
    print(spec.render(report), flush=True)
    return report
