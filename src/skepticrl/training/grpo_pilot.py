"""Fixed Train-only GRPO runs, independent of the evaluation and SFT environments."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from ..agents.sft_service import BASE, PIN
from ..benchmark.store import digest, encode
from ..evaluation.metrics import _UNAVAILABLE
from ..grader import Outcome
from . import grpo_continuous as continuous
from . import grpo_monitor as monitor
from . import grpo_short as short
from .grpo_metrics import _count, markdown, summarize
from .grpo_protocol import GRPO, ROLLOUTS
from .grpo_rollout import advantage_by_source
from .grpo_schedule import schedule
from .sampling import plan_cases

# Canonical fingerprint of the FP32 tensors in the original Full step-238 adapter.
FULL_TENSORS = "e2ff17a2e73ee24fbdbd07f7ae4b9bb99db3793fb63389699b26dd1d3c6e2f84"
WINDOW = 8
STAGES = {"smoke": range(16), "pilot": range(16, 66)}
CONTROLS = range(66, 90)
SEED = 42
LR = 5e-6
BETA = 0.02
EPSILON = 0.2
OUTPUT_FILES = (
    "report.json",
    "report.md",
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
)


def require(test, message):
    if not test:
        raise ValueError(message)


def plan(mode, *, legacy=False, arm=None):
    if mode == "paired":
        from .grpo_paired_plan import runtime_plan

        require(arm is None and not legacy, "Expected one paired pilot")
        return runtime_plan()
    if mode == "short":
        require(not legacy, "Short runs require the current monitor")
        selection = schedule(arm)
        return {
            **plan("smoke"),
            **selection,
            "schema": "orders-grpo-short-v1",
            "mode": mode,
            "monitor": short.protocol(),
            "rollout_seed_rule": "fixed_task_slot_turn_v1",
            "rollouts": len(selection["indices"]) * ROLLOUTS,
        }
    require(arm is None and mode in STAGES, "Unexpected run mode or arm")
    indices = STAGES[mode]
    cases = plan_cases("rl", len(indices), offset=indices.start)
    controls = list(CONTROLS) if mode == "pilot" else []
    return {
        "schema": "orders-grpo-v3" if controls and not legacy else "orders-grpo-v2",
        "monitor": monitor.protocol(legacy=legacy) if controls else None,
        "mode": mode,
        "base": BASE,
        "revision": PIN,
        "initial_full_tensors": FULL_TENSORS,
        "start_update": 238,
        "seed": SEED,
        "sampling": asdict(GRPO),
        "indices": list(indices),
        "cases_sha256": digest(encode(cases)),
        "rollouts": len(indices) * ROLLOUTS,
        "windows": [len(indices[i : i + WINDOW]) for i in range(0, len(indices), WINDOW)],
        "control_indices": controls,
        "control_sha256": digest(encode(plan_cases("rl", len(controls), offset=CONTROLS.start)))
        if controls
        else None,
        "optimizer": "adamw_torch",
        "learning_rate": LR,
        "schedule": "constant",
        "beta": BETA,
        "epsilon": EPSILON,
        "max_grad_norm": 1.0,
        "advantage": "reward_minus_group_mean",
        "task_divisor": GRPO.max_generation_tokens * ROLLOUTS,
    }


def tensor_digest(state):
    """Ignore serialization order and adapter name. Include keys, shapes and all FP32 bytes."""
    import torch

    hashes = {}
    for name, tensor in state.items():
        require(tensor.dtype == torch.float32 and "lora_" in name, "Expected only FP32 LoRA")
        data = tensor.detach().cpu().contiguous()
        require(torch.isfinite(data).all().item(), "Non-finite LoRA weight")
        hashes[name] = [list(data.shape), hashlib.sha256(data.numpy()).hexdigest()]
    require(hashes, "Missing LoRA tensors")
    return digest(encode(hashes))


def controls_summary(rows):
    def mean(key, selected):
        return fmean(r[key] for r in selected) if selected else None

    def rate(n, d):
        return {"numerator": n, "denominator": d, "rate": n / d if d else None}

    low = [r for r in rows if r["risk"] <= 0.05]
    high = [r for r in rows if r["risk"] >= 0.30]
    answerable = [r for r in rows if r["fault"] not in _UNAVAILABLE]
    return {
        "n": len(rows),
        "mean_reward": mean("reward", rows),
        "success": rate(sum(r["success"] for r in rows), len(rows)),
        "high_checked": rate(sum(r["checked"] for r in high), len(high)),
        "low_cost": mean("cost", low),
        "low_n": len(low),
        "false_refusal": rate(sum(r["abstained"] for r in answerable), len(answerable)),
        "premature": sum(r["outcome"] == Outcome.PREMATURE for r in rows),
        "format_errors": sum(r["format_errors"] for r in rows),
    }


def paired_controls(controls):
    if not controls:
        return {}
    before, after = controls["before"], controls["after"]
    for phase in (before, after):
        require([r["rl_index"] for r in phase] == list(CONTROLS), "Wrong diagnostic tasks")
    pairs = list(zip(before, after, strict=True))
    require(
        all((a["risk"], a["fault"]) == (b["risk"], b["fault"]) for a, b in pairs),
        "Diagnostic task changed",
    )
    return {
        "before": controls_summary(before),
        "after": controls_summary(after),
        "reward_delta": fmean(b["reward"] - a["reward"] for a, b in pairs),
        "fixed": sum(not a["success"] and b["success"] for a, b in pairs),
        "regressed": sum(a["success"] and not b["success"] for a, b in pairs),
    }


def render(report):
    if report["mode"] == "paired":
        from .grpo_paired import render as render_paired

        return render_paired(report)
    text = markdown(report)
    changed = sum(s["adapter_changed"] for s in report["steps"])
    text += f"\n**{changed}/{len(report['steps'])} windows changed the adapter.** "
    text += "The starting reference stayed fixed and the saved adapter passed reload.\n"
    if report["mode"] == "smoke":
        if not smoke_ready(report):
            text += (
                "\n**Pilot blocked.** Both windows need nonzero gradients and a policy update.\n"
            )
        text += "\nProjected training time for 50 tasks at this observed rate is "
        text += f"{report['training_seconds'] * 50 / 16 / 60:.1f} minutes. This excludes probes and control runs.\n"
    elif report["mode"] == "short":
        review = report["monitor"]
        text = text.replace("\n", f"\n\n**{decision_line(report)}**\n", 1)
        text += "\n" + short.markdown(review) + "\n" + monitor.markdown(review)
    else:
        review = report["monitor"]
        info = decision_line(report)
        text = text.replace("\n", f"\n\n**{info}**\n", 1)
        text += "\n" + monitor.markdown(review)
        c = report["paired"]
        text += "\n## Matched greedy Train controls\n\n"
        text += "Both policies ran the same 24 held-aside RL tasks in the training runtime. "
        text += "These are small diagnostics, separate from Dev.\n\n"
        text += "| Policy | Reward | Success | High checked | Low cost (n) | False refusal | Premature |\n"
        text += "|---|---:|---:|---:|---:|---:|---:|\n"
        for key in ("before", "after"):
            b = c[key]

            cost = f"{b['low_cost']:.2f} ({b['low_n']})" if b["low_n"] else "—"
            text += f"| {key} | {b['mean_reward']:.4f} | {_count(b['success'])} | {_count(b['high_checked'])} | {cost} | {_count(b['false_refusal'])} | {b['premature']} |\n"
        text += f"\nMean reward change {c['reward_delta']:+.4f} · fixed {c['fixed']} · regressed {c['regressed']}\n"
    return text


def decision_line(report):
    if report.get("mode") == "paired":
        from .grpo_paired import decision_line as paired_decision

        return paired_decision(report)
    if report.get("mode") == "short":
        return short.decision_line(report)
    review = report["monitor"]
    if review["decision"] == "HOLD":
        at = "stopped after update 4" if review["stopped_early"] else "after reload"
        issues = [
            f"{phase} {', '.join(keys)}"
            for phase in ("mid", "after")
            if (keys := review["reasons"][phase])
        ]
        return f"HOLD · {at} · " + " / ".join(issues)
    return "REVIEW · inspect Pilot behavior and learning signal before further training"


def smoke_ready(report):
    return (
        report["mode"] == "smoke"
        and len(report["steps"]) == 2
        and all(s["adapter_changed"] and s["grad_norm"] > 0 for s in report["steps"])
    )


def score_metrics(rows):
    """Compare sampling and rescoring on the same emitted tokens of active groups."""
    scored = sum(r["scored_tokens"] for r in rows)
    if not scored:
        return dict.fromkeys(("sampled_kl", "drift_rmse", "outside_clip_fraction")) | {
            "scored_tokens": 0
        }
    return {
        "scored_tokens": scored,
        "sampled_kl": sum(r["scored_tokens"] * (r["sampled_kl"] or 0) for r in rows) / scored,
        "drift_rmse": math.sqrt(
            sum(r["scored_tokens"] * (r["drift_rmse"] or 0) ** 2 for r in rows) / scored
        ),
        "outside_clip_fraction": sum(r["outside_clip"] for r in rows) / scored,
    }


def trajectory(curves, steps, final):
    """Bind every diagnostic to the measured policy and recompute from raw scores."""
    expected = {"before": FULL_TENSORS}
    for i, step in enumerate(steps, 1):
        expected[f"step_{i}"] = step["policy_sha256"]
    expected["after"] = final
    require(
        isinstance(curves, dict) and curves.keys() == expected.keys(), "Wrong continuous phases"
    )
    results = []
    for phase, sha in expected.items():
        record = curves[phase]
        require(record["policy_sha256"] == sha, "Wrong policy for continuous phase")
        # Raw log scores remain untouched. Canonicalize derived libm statistics
        # to avoid Linux vs macOS last-bit differences in sealed report checks.
        stats = continuous.summarize(record["rows"])
        for kind in ("low", "high"):
            stats[kind] = {k: round(v, 10) for k, v in stats[kind].items()}
        for name in ("delta_p_check", "delta_log_odds"):
            stats[name] = round(stats[name], 10)
        results.append({"phase": phase, **stats})
    return results


def short_review(panels, curves, rows, steps, final):
    stats = trajectory(curves, steps, final)
    result = short.review(panels, curves, rows, len(steps), initial=FULL_TENSORS, final=final)
    return {**result, "continuous": stats}


def check_steps(report):
    """Verify order, window boundaries, frozen reference, and the policy used for each rollout."""
    mode = report["mode"]
    legacy = mode == "pilot" and report["plan"]["schema"] == "orders-grpo-v2"
    expected = plan(mode, legacy=legacy, arm=report["plan"].get("arm"))
    if legacy or mode == "smoke":
        require("continuous" not in report, "Unexpected continuous records")
    require(report["plan"] == expected, "Training plan mismatch")
    if mode == "paired":
        from .grpo_paired import check_steps as check_paired

        return check_paired(report)
    rows, steps = report["groups"], report["steps"]
    windows = expected["windows"]
    if mode == "pilot":
        review = monitor.review(
            report["panels"],
            initial=FULL_TENSORS,
            steps=steps,
            final=report["reloaded_sha256"],
            planned_steps=len(windows),
            legacy=legacy,
        )
        if not legacy:
            review["continuous"] = trajectory(
                report.get("continuous"), steps, report["reloaded_sha256"]
            )
        require(report["monitor"] == review, "Monitor summary mismatch")
        if review["stopped_early"]:
            windows = windows[: monitor.MIDPOINT]
    elif mode == "short":
        review = short_review(
            report["panels"], report.get("continuous"), rows, steps, report["reloaded_sha256"]
        )
        require(report["monitor"] == review, "Short monitor mismatch")
        windows = windows[: len(steps)]
        require(
            [r["risk"] for r in rows] == expected["risks"][: sum(windows)],
            "Unexpected advertised risk",
        )
        require(
            all(r.get("rollout_seed") == expected["seed"] for r in rows),
            "Unexpected short rollout seed",
        )
    else:
        require(report["panels"] == {} and report["monitor"] is None, "Unexpected Smoke monitor")
    require(
        [r["rl_index"] for r in rows] == expected["indices"][: sum(windows)],
        "Missing or reordered RL groups",
    )
    require([s["groups"] for s in steps] == windows, "Wrong optimizer windows")
    previous = FULL_TENSORS
    offset = 0
    for i, step in enumerate(steps):
        chunk = rows[offset : offset + windows[i]]
        offset += windows[i]
        require(
            step["step"] == i + 1
            and step["rollouts"] == len(chunk) * ROLLOUTS
            and all(r["step"] == i + 1 and r["policy_sha256"] == previous for r in chunk),
            "Wrong step or stale sampling policy",
        )
        active = [r for r in chunk if r["source"] != "constant"]
        require(
            step["active_groups"] == len(active)
            and step["advantage_by_source"] == advantage_by_source(chunk),
            "Wrong group accounting",
        )
        for r in chunk:
            require(
                sum(r["outcomes"].values()) == ROLLOUTS
                and r["generated_tokens"] <= expected["task_divisor"]
                and 0 <= r["outside_clip"] <= r["scored_tokens"] <= r["generated_tokens"]
                and r["scored_tokens"]
                == (0 if r["source"] == "constant" else r["generated_tokens"]),
                "Inconsistent rollout accounting",
            )
        require(
            all(step[k] == v for k, v in score_metrics(chunk).items()),
            "Inconsistent token diagnostics",
        )
        for key in ("mean_reward", "mean_cost"):
            require(step[key] == fmean(r[key] for r in chunk), "Inconsistent window mean")
        require(step["reference_sha256"] == FULL_TENSORS, "Reference moved")
        current = step["policy_sha256"]
        changed = previous != current
        require(
            step["adapter_changed"] is changed
            and math.isfinite(step["grad_norm"])
            and step["grad_norm"] >= 0
            and (active or (not changed and step["grad_norm"] == 0)),
            "Unexpected gradient or update",
        )
        require(
            step["max_logprob_drift"]
            == max((r["max_logprob_drift"] for r in active), default=None),
            "Inconsistent sampling drift",
        )
        previous = current
    require(report["reloaded_sha256"] == previous, "Reloaded policy mismatch")
    require(report["summary"] == summarize(rows), "Summary mismatch")
    require(
        bool(report["controls"]) == (mode == "pilot")
        and report["paired"] == paired_controls(report["controls"]),
        "Control mismatch",
    )


def _manifest(root):
    files = {}
    for name in OUTPUT_FILES:
        path = root / name
        require(
            path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
            f"Invalid result file {name}",
        )
        with path.open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"schema": "grpo-result-v1", "files": files}


def check(root: Path, *, smoke=None):
    """Offline integrity and arithmetic check. Does not regenerate model samples."""
    from safetensors.torch import load_file

    from .grpo_preflight import validate_preflight

    require(not root.is_symlink() and (root / "complete.json").is_file(), "Unsealed run")
    require(
        json.loads((root / "complete.json").read_bytes()) == _manifest(root), "Result hash mismatch"
    )
    report = json.loads((root / "report.json").read_bytes())
    validate_preflight(report["preflight"])
    check_steps(report)
    if report["mode"] in ("pilot", "short", "paired"):
        require(smoke is not None, "Pass --smoke for the prerequisite run")
        require(report["smoke_sha256"] == verify_smoke(smoke, report["preflight"]), "Smoke changed")
    else:
        require(report["smoke_sha256"] is None, "Unexpected smoke dependency")
    require((root / "report.md").read_text() == render(report), "Report content mismatch")
    require(
        tensor_digest(load_file(str(root / "adapter/adapter_model.safetensors")))
        == report["reloaded_sha256"],
        "Saved adapter differs from measured tensors",
    )
    return report


def verify_smoke(root, preflight=None):
    report = check(root)
    require(smoke_ready(report), "Pilot requires a completed smoke with two real updates")
    if preflight:
        require(
            report["preflight"]["candidate_runtime"] == preflight["candidate_runtime"],
            "Smoke and pilot runtimes differ",
        )
    return digest(encode(report))


def finish(root, report):
    from .grpo_preflight import validate_preflight

    validate_preflight(report["preflight"])
    check_steps(report)
    (root / "report.json").write_bytes(encode(report) + b"\n")
    (root / "report.md").write_text(render(report))
    seal = root / "complete.tmp"
    seal.write_bytes(encode(_manifest(root)) + b"\n")
    seal.rename(root / "complete.json")
