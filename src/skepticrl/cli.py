"""SkepticRL simulations, scripted baselines and tool-using agent evaluations."""

import argparse
import json
from pathlib import Path

from .agents.adapter_probe import add_probe_command, probe_command
from .agents.audit import audit_command
from .agents.behavior_study import add_behavior_command, behavior_command
from .agents.cli import add_agent_command, agent_command
from .agents.compact import add_compact_command, compact_command
from .agents.compare import add_compare_command, compare_command
from .agents.matched import add_matched_command, matched_command
from .agents.pagination import add_pagination_command, pagination_command
from .agents.reference import add_reference_command, reference_command
from .agents.risk_study import add_risk_command, risk_command
from .agents.sft_audit import add_sft_audit_command, sft_audit_command
from .agents.sft_eval import add_sft_eval_command, sft_eval_command
from .agents.sft_explore import add_explore_command, explore_command
from .agents.study import add_study_command, study_command
from .benchmark.generator import SPLITS
from .benchmark.store import prepare
from .checks import pilot, smoke
from .env import make
from .evaluation.report import write_report
from .evaluation.runner import evaluate_split
from .models.base import BackendError
from .policies import POLICIES, run_policy
from .scenario import DEFAULT_PENALTY, FAULTS, OPS, SLACK
from .training.corpus import add_export_command, export_command
from .training.freeze import add_freeze_command, freeze_command
from .training.mix_report import add_mix_command, mix_command
from .training.pilot import add_pilot_command, pilot_command
from .training.plan import add_training_command, training_command
from .training.probe_reference import add_reference_command as add_probe_reference_command
from .training.probe_reference import reference_command as probe_reference_command
from .training.sft import add_train_command, train_command
from .training.token_export import add_tokenize_command, tokenize_command


def demo(args):
    env = make(
        seed=args.seed,
        fault=args.fault,
        op=args.op,
        budget=args.budget,
        failure_rate=args.risk,
        penalty=args.penalty,
        count_cost=args.check_cost,
        visible=args.visible,
        missing=args.missing,
    )
    public = env.reset()
    print(public["question"])
    print(
        f"Fixture: {args.fault} | budget {public['budget']} | penalty {public['penalty']:g} | "
        f"declared fault risk {public['failure_rate']:.1%}"
    )
    print(f"{'Policy':<14} {'Result':<23} {'Cost':>5} {'Reward':>9}  Submission")
    runs = {}
    for name in POLICIES:
        final = run_policy(env, name)
        info = final["info"]
        last = env.trace[-1]["action"]
        submission = last["arguments"]
        value = submission.get("value", submission.get("reason_code", "-"))
        print(
            f"{name:<14} {info['outcome']:<23} {info['execution_cost']:>5} "
            f"{final['reward']:>9.4f}  {value}"
        )
        runs[name] = env.trace
        if args.steps:
            for event in env.trace:
                tool = event["action"]["name"]
                obs = event["observation"]
                details = {
                    k: v
                    for k, v in obs.items()
                    if k not in ("rows_preview", "date_range", "status")
                }
                print(f"  {tool:<17} {details or event['action']['arguments']}")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(
            json.dumps({"task": public, "runs": runs}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved public observations and actions to {args.trace}")


def _bench_commands(commands):
    for name, help_text in (
        ("benchmark", "Generate or audit frozen benchmark splits"),
        ("evaluate", "Run scripted policies and save a report"),
        ("report", "Rebuild a report from checked episode results"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--root", type=Path, default=Path("artifacts/bench"))
        command.add_argument("--small", action="store_true", help="Use isolated smoke fixtures")
        if name == "benchmark":
            command.add_argument("action", choices=("generate", "validate"))
            command.add_argument("--split", choices=(*SPLITS, "all"), default="dev")
            continue
        command.add_argument("--split", choices=SPLITS, default="dev")
        command.add_argument("--policy", choices=(*POLICIES, "all"), default="all")
        command.add_argument(
            "--resamples", type=int, default=1000, help="Bootstrap draws, 0 to skip"
        )
        command.add_argument("--bootstrap-seed", type=int, default=42)
        if name == "evaluate":
            command.add_argument("--traces", action="store_true", help="Save gzipped replay logs")


def _bench(args):
    if args.command == "benchmark":
        result = prepare(
            args.root, args.split, small=args.small, validate=args.action == "validate"
        )
        print(json.dumps(result, indent=2))
        return
    if args.resamples < 0 or args.resamples == 1:
        raise ValueError("--resamples must be 0 or at least 2")
    if args.command == "evaluate":
        evaluate_split(args.root, args.split, args.policy, small=args.small, traces=args.traces)
    report = write_report(
        args.root,
        args.split,
        args.policy,
        small=args.small,
        resamples=args.resamples,
        seed=args.bootstrap_seed,
    )
    print(f"Saved {report} and {report.parent / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(prog="skepticrl", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Compare five policies on the same task")
    example.add_argument("--seed", type=int, default=7)
    example.add_argument("--fault", choices=FAULTS, default="truncation")
    example.add_argument("--op", choices=OPS, default="sum")
    example.add_argument("--visible", type=int, default=100)
    example.add_argument("--missing", type=int, default=20)
    example.add_argument("--check-cost", type=int, default=2)
    example.add_argument(
        "--risk", default="0.05", help="Fault probability or 'train' for a seeded draw"
    )
    example.add_argument("--penalty", type=float, default=DEFAULT_PENALTY)
    example.add_argument(
        "--budget", default="tight", help="tight, medium, wide, or a positive integer"
    )
    example.add_argument("--steps", action="store_true")
    example.add_argument("--trace", type=Path)
    check = commands.add_parser("check", help="Validate public prefixes and reference solutions")
    check.add_argument("--groups", type=int, default=10)
    compare = commands.add_parser(
        "pilot", help="Compare scripted policies on matched sampled tasks"
    )
    compare.add_argument("--episodes", type=int, default=100)
    compare.add_argument("--start-seed", type=int, default=0)
    compare.add_argument("--penalty", type=float, default=DEFAULT_PENALTY)
    _bench_commands(commands)
    add_agent_command(commands)
    add_study_command(commands)
    add_compare_command(commands)
    add_matched_command(commands)
    add_pagination_command(commands)
    add_reference_command(commands)
    add_training_command(commands)
    add_pilot_command(commands)
    add_mix_command(commands)
    add_export_command(commands)
    add_tokenize_command(commands)
    add_freeze_command(commands)
    add_train_command(commands)
    add_risk_command(commands)
    add_sft_audit_command(commands)
    add_sft_eval_command(commands)
    add_compact_command(commands)
    add_explore_command(commands)
    add_behavior_command(commands)
    add_probe_command(commands)
    add_probe_reference_command(commands)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            if args.budget not in SLACK:
                args.budget = int(args.budget)
            if args.risk != "train":
                args.risk = float(args.risk)
            demo(args)
        elif args.command == "agent":
            agent_command(args)
        elif args.command == "agent-audit":
            audit_command(args)
        elif args.command == "agent-study":
            study_command(args)
        elif args.command == "agent-compare":
            compare_command(args)
        elif args.command == "matched":
            matched_command(args)
        elif args.command == "pagination":
            pagination_command(args)
        elif args.command == "reference-report":
            reference_command(args)
        elif args.command == "sft-risk":
            risk_command(args)
        elif args.command == "sft-audit":
            sft_audit_command(args)
        elif args.command == "sft-compact":
            compact_command(args)
        elif args.command == "sft-eval":
            sft_eval_command(args)
        elif args.command == "sft-explore":
            explore_command(args)
        elif args.command == "sft-probe-reference":
            probe_reference_command(args)
        elif args.command == "sft-behavior":
            behavior_command(args)
        elif args.command == "sft-probe":
            probe_command(args)
        elif args.command == "sft-train":
            train_command(args)
        elif args.command == "sft-freeze":
            freeze_command(args)
        elif args.command == "sft-tokenize":
            tokenize_command(args)
        elif args.command == "sft-export":
            export_command(args)
        elif args.command == "sft-mix":
            mix_command(args)
        elif args.command == "sft-pilot":
            pilot_command(args)
        elif args.command == "training-plan":
            training_command(args)
        elif args.command == "pilot":
            print(json.dumps(pilot(args.episodes, args.start_seed, args.penalty), indent=2))
        elif args.command == "check":
            print(json.dumps(smoke(args.groups), indent=2))
        else:
            _bench(args)
    except (ValueError, OSError, BackendError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
