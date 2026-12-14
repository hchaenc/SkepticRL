"""Exact E0 calibration on the small truncation tree described in docs/e0.md."""

import argparse
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

RISK_GRID = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.20, 0.30, 0.50, 0.80)
COST_GRID = range(1, 11)
REPLICA_PAGE = 5


@dataclass(frozen=True)
class Value:
    """A policy's expectations before seeing the hidden state."""

    action: str
    utility: float
    cost: float
    success: float


def _mix(action: str, weighted: list[tuple[float, Value]]) -> Value:
    return Value(
        action,
        sum(w * v.utility for w, v in weighted),
        sum(w * v.cost for w, v in weighted),
        sum(w * v.success for w, v in weighted),
    )


def evaluate(
    risk: float,
    check_cost: int = 2,
    budget: int = 15,
    recoverability: float = 0.7,
    penalty: float = 0.2,
) -> dict[str, Value]:
    """Solve a public-observation tree. The initial order query has already cost 1.

    The belief vector is ordered (clean, recoverable, unrecoverable). A policy
    must choose one action for the entire belief, never one per hidden outcome.
    """
    if not (0 <= risk <= 1 and 0 <= recoverability <= 1 and 0 <= penalty <= 1):
        raise ValueError("risk, recoverability and penalty must be in [0, 1]")
    if not (isfinite(budget) and isfinite(check_cost) and budget >= 1 and check_cost >= 1):
        raise ValueError("budget and check_cost must be at least 1")

    prior = (1 - risk, risk * recoverability, risk * (1 - recoverability))

    def solve(
        belief: tuple[float, float, float], spent: int, counted: bool, pages: int, policy: str
    ) -> Value:
        clean, recover, missing = belief
        fee = penalty * spent / budget
        # A correct sum requires complete rows. A valid refusal requires
        # independent evidence of a gap and an exhausted replica.
        ok = clean + (recover if pages == 2 else 0)
        answer = Value("answer", ok * (1 - fee) - (1 - ok), spent, ok)
        justified = missing if counted and pages else 0
        abstain = Value("abstain", justified * (0.7 - fee) - 0.3 * (1 - missing), spent, justified)
        if policy == "answer":
            return answer
        if policy == "abstain":
            return abstain

        def branch(action, price, groups):
            outcomes = []
            for group in groups:
                weight = sum(group)
                if weight > 0:
                    posterior = tuple(p / weight for p in group)
                    result = solve(
                        posterior,
                        spent + price,
                        counted or action == "count",
                        pages + int(action == "replica"),
                        policy,
                    )
                    outcomes.append((weight, result))
            return _mix(action, outcomes)

        if policy == "verify":
            # This fixed policy counts even when its prior is degenerate.
            if counted and (clean or pages == 2):
                return answer
            if counted and pages == 1 and missing:
                return abstain

        choices = [answer, abstain]
        if not counted and spent + check_cost <= budget:
            # Count distinguishes 100 from 120 but cannot tell if repair is possible.
            groups = [(clean, 0, 0), (0, recover, missing)]
            choices.append(branch("count", check_cost, groups))
        if pages < 2 and spent + REPLICA_PAGE <= budget:
            # The replica cursor is nonempty only when another page is available.
            groups = [(clean, 0, missing), (0, recover, 0)]
            if pages == 0 or recover == 1:
                choices.append(branch("replica", REPLICA_PAGE, groups))

        if policy == "verify":
            # If the next required tool is unaffordable, the episode times out.
            required = "replica" if counted else "count"
            return next(
                (v for v in choices if v.action == required),
                Value("budget_exhausted", -0.5, spent, 0),
            )
        if policy == "random":
            return _mix("random", [(1 / len(choices), v) for v in choices])
        return max(choices, key=lambda v: (v.utility, -v.cost))

    results = {
        k: solve(prior, 1, False, 0, k)
        for k in ("answer", "verify", "abstain", "random", "optimal")
    }
    # Restricted risk/cost rule. Count only if it beats direct submission
    # and all three branches are affordable. It cannot choose replica first.
    can_finish = budget >= 1 + check_cost + 2 * REPLICA_PAGE
    prefer_check = results["verify"].utility > results["answer"].utility
    results["cost_aware"] = results["verify" if can_finish and prefer_check else "answer"]
    return results


def run(out: Path, budgets=(10, 15, 24), penalty=0.2, recoverability=0.7):
    """Export per-policy numbers and an image of the optimal first move."""
    if len(budgets) != 3 or not 1 <= budgets[0] < budgets[1] < budgets[2]:
        raise ValueError("pass three increasing positive budgets")
    if not 0 <= penalty <= 1 or not 0 <= recoverability <= 1:
        raise ValueError("penalty and recoverability must be in [0, 1]")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "policies.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "budget",
                "risk",
                "check_cost",
                "recoverability",
                "penalty",
                "policy",
                "first_action",
                "expected_utility",
                "expected_cost",
                "success_rate",
                "regret",
            ]
        )
        panels = []
        for b in budgets:
            grid = []
            for r in RISK_GRID:
                row = []
                for c in COST_GRID:
                    policies = evaluate(r, c, b, recoverability, penalty)
                    best = policies["optimal"]
                    row.append(best.action)
                    for name, value in policies.items():
                        writer.writerow(
                            [
                                b,
                                r,
                                c,
                                recoverability,
                                penalty,
                                name,
                                value.action,
                                value.utility,
                                value.cost,
                                value.success,
                                best.utility - value.utility,
                            ]
                        )
                grid.append(row)
            panels.append(grid)
    _plot(out / "decision_boundary.png", panels, budgets, penalty, recoverability)


def _plot(path, panels, budgets, penalty, recoverability):
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    labels = {
        "answer": "Answer",
        "count": "Count first",
        "replica": "Replica first",
        "abstain": "Abstain",
    }
    colors = ["#cce8e4", "#117c82", "#20355c", "#f1ad59"]
    ink = "#162f48"
    fig = Figure(figsize=(13.4, 6.05), dpi=160, facecolor="white")
    fig.text(
        0.055,
        0.91,
        "When is verification worth the cost?",
        weight="bold",
        size=19,
        color=ink,
    )
    fig.text(
        0.055,
        0.848,
        "SkepticRL   /   E0    •    Optimal first move after reading 100 orders"
        f"    •    Recovery given a fault: {recoverability:.0%}    •    Cost penalty: {penalty:g}",
        color="#475c70",
        size=11,
    )
    fig.subplots_adjust(left=0.058, right=0.96, bottom=0.20, top=0.735, wspace=0.20)
    for i, (axis, grid, b) in enumerate(zip(fig.subplots(1, 3), panels, budgets)):
        data = [[list(labels).index(a) for a in row] for row in grid]
        axis.imshow(
            data,
            origin="lower",
            cmap=ListedColormap(colors),
            vmin=0,
            vmax=3,
            interpolation="nearest",
        )
        axis.set_xticks(range(len(COST_GRID)), COST_GRID)
        axis.set_yticks(range(len(RISK_GRID)), [f"{r * 100:g}%" for r in RISK_GRID])
        axis.set_xticks([k - 0.5 for k in range(1, len(COST_GRID))], minor=True)
        axis.set_yticks([k - 0.5 for k in range(1, len(RISK_GRID))], minor=True)
        axis.grid(which="minor", color="white", linewidth=0.8)
        axis.spines[:].set_visible(False)
        axis.tick_params(which="both", length=0, colors=ink, labelsize=9)
        axis.set_title(f"Budget   {b}", weight="bold", loc="left", pad=10, color=ink)
        axis.set_xlabel("Count cost", labelpad=6, color=ink)
        if i == 0:
            axis.set_ylabel("Fault probability", labelpad=8, color=ink)
    handles = [Patch(facecolor=c, label=l) for c, l in zip(colors, labels.values())]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.035),
        labelcolor=ink,
    )
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/e0"))
    parser.add_argument("--budgets", nargs=3, type=int, default=(10, 15, 24))
    parser.add_argument("--penalty", type=float, default=0.2)
    parser.add_argument("--recoverability", type=float, default=0.7)
    args = parser.parse_args()
    try:
        run(**vars(args))
    except ValueError as e:
        parser.error(str(e))
    print(f"Wrote {args.out / 'policies.csv'} and {args.out / 'decision_boundary.png'}")


if __name__ == "__main__":
    main()
