"""Replay or explicitly collect the frozen Dev cohort outside the AB selection Pilot."""

import json
import os
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from ..benchmark.store import digest, encode, load_split, open_case
from ..evaluation.agent_report import _format_metrics
from ..evaluation.comparison import compare_policies
from ..evaluation.metrics import _UNAVAILABLE
from ..evaluation.replay import episode_behavior
from ..evaluation.runner import episode_row
from ..evaluation.skill_comparison import PRIMARY_SKILLS, SECONDARY_SKILLS, compare_skills
from ..evaluation.skill_report import skill_markdown
from ..evaluation.skills import skill_flags, skill_metrics
from ..policies import run_policy
from ..training.eval_adapters import final_adapters
from . import sft_service
from .batch import _save, evaluate_agents, remaining_cases
from .cli import _progress, preflight
from .matched import audited_ab
from .study import REVISION, study_runs

_RULES = ("direct", "verify", "adaptive_plus")
_SEED = 42
_DRAWS = 1000


def add_sft_eval_command(commands):
    p = commands.add_parser(
        "sft-eval", help="Replay saved Dev skills or explicitly collect all three SFT controls"
    )
    p.add_argument("--root", type=Path, default=Path("artifacts/bench"))
    p.add_argument("--backend", choices=("vllm", "mock"), default="vllm", help="Saved run type")
    p.add_argument("--out", type=Path, help="Destination for aggregate JSON and Markdown")
    p.add_argument(
        "--checkpoints", type=Path, help="Include both final arms from the LoRA train directory"
    )
    p.add_argument("--launch", type=Path, help="Verified server launch JSON for all three runs")
    p.add_argument("--proof", type=Path, help="Runtime adapter check from sft-probe")
    p.add_argument("--base-url", help="Explicit vLLM endpoint for preflight or collection")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Print the offline service plan and hashes"
    )
    mode.add_argument("--preflight", action="store_true", help="Query one fixture for each model")
    mode.add_argument("--collect", action="store_true", help="Run Base, Full and Selective on Dev")


def _plan_json(configs, adapters):
    return {
        label: {
            "model": cfg.model,
            "revision": cfg.revision,
            "run_id": cfg.run_id,
            **adapters.get(label, {}),
        }
        for label, cfg in configs.items()
    }


def evaluation_plan(backend="vllm", checkpoints=None, launch=None):
    """Each serving alias binds both the LoRA weights and PEFT config to the run."""
    base = study_runs("remaining", backend)["AB"]
    if backend == "vllm":
        base = replace(base, revision=REVISION)
    configs = {"base": base}
    adapters = {}
    if checkpoints is not None:
        if backend != "vllm":
            raise ValueError("A mock run cannot represent a trained adapter")
        configs["base"] = replace(base, run_id="sft-base-238")
        adapters = final_adapters(checkpoints)
        for arm, meta in adapters.items():
            name = f"sft-{arm}-{meta['update']}"
            sha = meta["adapter_sha256"]
            configs[arm] = replace(base, model=f"{name}-{sha}", run_id=f"{name}-{sha[:16]}")
    if launch is not None:
        if not adapters:
            raise ValueError("A launch record requires both --checkpoints arms")
        plan = _plan_json(configs, adapters)
        record = sft_service.read_launch(launch, plan)
        launch_id = record["launch_id"]
        names = sft_service.names(plan, launch_id)
        configs = {
            arm: replace(
                cfg, model=names[arm], run_id=f"{cfg.run_id}-{launch_id}", sft_launch=record
            )
            for arm, cfg in configs.items()
        }
    return configs, adapters


def checked_configs(configs, proof, base_url=None):
    """Bind every saved arm to the checked probability fingerprint for this launch."""
    if not proof:
        raise ValueError("Run sft-probe first and provide its report with --proof")
    from .adapter_probe import read_proof

    record = read_proof(proof, configs, base_url)
    return {
        label: replace(cfg, sft_proof_sha256=record["sha256"]) for label, cfg in configs.items()
    }


def _script_rows(cases, policies=_RULES, *, split="dev"):
    """Re-execute public-interface controls to measure receipts absent from old score files."""
    arms = {policy: [] for policy in policies}
    for case in cases:
        env = open_case(case)
        task = env.reset()
        ids = {k: case[k] for k in ("track", "task_id", "group_id")}
        for policy, rows in arms.items():
            final = run_policy(env, policy)  # resets the world before each control
            rows.append(
                {
                    **ids,
                    "split": split,
                    **episode_row(env, task, policy, final, 0),
                    "behavior": episode_behavior(env),
                    "skills": skill_flags(env.trace),
                }
            )
    return arms


def _diagnostics(rows):
    sample = [r for r in rows if r["track"] == "deployment"]
    triplets = [r for r in rows if r["track"] == "paired"]
    phases = {
        "clean": [r for r in triplets if r["fault"] == "clean"],
        "recovery": [r for r in triplets if r["fault"] in ("stale", "truncation")],
        "refusal": [r for r in triplets if r["fault"] in _UNAVAILABLE],
    }
    clean = [r for r in sample if r["fault"] == "clean"]
    return {
        "sampled_mean_cost": fmean(r["cost"] for r in sample),
        "sampled_clean_mean_cost": fmean(r["cost"] for r in clean) if clean else None,
        "triplet_counts": {
            k: {"numerator": sum(r["success"] for r in part), "denominator": len(part)}
            for k, part in phases.items()
        },
        "skills": skill_metrics(rows),
    }


def _summarize(arms, models):
    stats = compare_policies(arms, resamples=_DRAWS, seed=_SEED)
    for label, metrics in stats["arms"].items():
        rows = arms[label]
        metrics.update(_diagnostics(rows))
        if label in models:
            metrics["format"] = _format_metrics(rows)
            metrics["truncated_episodes"] = sum(r["truncations"] > 0 for r in rows)
            metrics["mean_completion_tokens"] = fmean(r["completion_tokens"] for r in rows)
    # Models precede rules. Every Adaptive+ contrast is rule minus model.
    stats["pairs"] = [p for p in stats["pairs"] if p["left"] in models]
    if len(models) > 1:
        stats["skill_protocol"] = {
            "primary": list(PRIMARY_SKILLS),
            "secondary": list(SECONDARY_SKILLS),
            "contrast": "right_minus_left",
            "bootstrap": "paired_within_track_whole_triplets",
            "mcnemar": "exact_two_sided_unadjusted_exploratory",
        }
        stats["skill_pairs"] = compare_skills(
            {name: arms[name] for name in models}, resamples=_DRAWS, seed=_SEED
        )
    return stats


def evaluate_skills(
    root: Path, *, backend="vllm", checkpoints=None, launch=None, proof=None
) -> dict:
    if checkpoints is not None and launch is None:
        raise ValueError("A paired comparison needs --launch from the verified service")
    configs, adapters = evaluation_plan(backend, checkpoints, launch)
    if adapters:
        configs = checked_configs(configs, proof)
    elif proof:
        raise ValueError("A probe report requires a paired evaluation")
    manifest, records = load_split(root, "dev", small=False)
    cases = remaining_cases(records)
    selection = digest(encode([c["task_id"] for c in cases]))
    sources = {"dev_sha256": manifest["sha256"], "selection_sha256": selection, "models": {}}
    if record := configs["base"].sft_launch:
        sources["service"] = {
            "launch_sha256": record["sha256"],
            "proof_sha256": configs["base"].sft_proof_sha256,
            "base_model": sft_service.BASE,
            "runtime": record["runtime"],
        }
    arms = {}
    for arm, cfg in configs.items():
        run = audited_ab(root, cfg, include_skills=True)
        saved = run["settings"]
        if saved["dataset"] != manifest or saved["selection_sha256"] != selection:
            raise ValueError(f"Unexpected Dev cohort for {arm}")
        arms[arm] = run["rows"]
        sources["models"][arm] = {
            "model": saved["model"],
            "revision": saved["revision"],
            "run_id": cfg.run_id,
            "config_sha256": run["config_sha256"],
            "episodes_sha256": run["episodes_sha256"],
            "traces_sha256": run["traces_sha256"],
            **adapters.get(arm, {}),
        }
    rules = _script_rows(cases)
    sources["controls_sha256"] = digest(encode(rules))
    return {
        "schema": "sft-dev-skills-v2" if adapters else "sft-dev-skills-v1",
        "backend": backend,
        "profile": "remaining",
        "resamples": _DRAWS,
        "bootstrap_seed": _SEED,
        "sources": sources,
        **_summarize({**arms, **rules}, configs),
    }


def _online(args):
    if not (args.checkpoints and args.launch and args.base_url) or args.backend != "vllm":
        raise ValueError("Online evaluation requires vllm, --checkpoints, --launch and --base-url")
    configs, _ = evaluation_plan(args.backend, args.checkpoints, args.launch)
    configs = checked_configs(configs, args.proof, args.base_url)
    key = os.environ.get("SKEPTICRL_API_KEY")
    for arm, cfg in configs.items():
        cfg = replace(cfg, base_url=args.base_url)
        if args.preflight:
            preflight(cfg, "pagination", key)
        else:
            print(f"Collecting {arm} ({cfg.run_id})", flush=True)
            evaluate_agents(args.root, cfg, api_key=key, resamples=0, progress=_progress)


def sft_eval_command(args):
    if args.preflight or args.collect:
        _online(args)
        return
    if args.base_url:
        raise ValueError("Only --preflight and --collect accept --base-url")
    if args.plan:
        if args.launch or args.proof:
            raise ValueError("Generate the plan before the server is launched")
        configs, adapters = evaluation_plan(args.backend, args.checkpoints)
        print(json.dumps(_plan_json(configs, adapters), indent=2))
        return
    result = evaluate_skills(
        args.root,
        backend=args.backend,
        checkpoints=args.checkpoints,
        launch=args.launch,
        proof=args.proof,
    )
    stage = "paired" if args.checkpoints else "baseline"
    out = args.out or args.root / "comparisons" / args.backend / "sft-eval" / stage
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    text = skill_markdown(result)
    out.mkdir(parents=True, exist_ok=True)
    _save(out / "skills.json", data.encode())
    _save(out / "skills.md", text.encode())
    print(f"Saved {out / 'skills.md'}")
