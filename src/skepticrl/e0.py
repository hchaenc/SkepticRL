"""Exact E0 calibration on the small truncation tree described in docs/e0.md."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from .scenario import DEFAULT_PENALTY, RISK_GRID, SLACK

COST_GRID = range(1, 11)
REPLICA_PAGE = 5
STRESS_CAPS = (10, 15, 24)


def _limits(check_cost: int) -> tuple[int, int, int]:
    """Worst-case costs for full reference, count-first, replica-first."""
    count_first = 1 + check_cost + 2 * REPLICA_PAGE
    replica_first = 1 + REPLICA_PAGE + max(REPLICA_PAGE, check_cost)
    return count_first + 1, count_first, replica_first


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
    penalty: float = DEFAULT_PENALTY,
) -> dict[str, Value]:
    """Solve a public-observation tree. The initial order query has already cost 1.

    The belief vector is ordered (clean, recoverable, unrecoverable). A policy
    must choose one action for the entire belief, never one per hidden outcome.
    """
    if not (0 <= risk <= 1 and 0 <= recoverability <= 1 and 0 <= penalty <= 1):
        raise ValueError("risk, recoverability and penalty must be in [0, 1]")
    if any(type(n) is not int or n < 1 for n in (budget, check_cost)):
        raise ValueError("budget and check_cost must be positive integers")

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

        def count():
            # A count separates clean from faulty, but cannot reveal recoverability.
            return branch("count", check_cost, [(clean, 0, 0), (0, recover, missing)])

        def replica():
            # The replica returns a next cursor only on page one of a recoverable case.
            return branch("replica", REPLICA_PAGE, [(clean, 0, missing), (0, recover, 0)])

        can_count = not counted and spent + check_cost <= budget
        has_cursor = pages == 1 and recover == 1
        can_read = (pages == 0 or has_cursor) and spent + REPLICA_PAGE <= budget

        if policy == "verify":
            if not counted:
                return count() if can_count else answer
            if clean or pages == 2:
                return answer
            return replica() if can_read else abstain
        if policy == "replica_first":
            if pages == 0:
                return replica() if can_read else answer
            if has_cursor:
                return replica() if can_read else abstain
            if pages == 2:
                return answer
            if counted:
                return answer if clean else abstain
            return count() if can_count else answer

        choices = [answer, abstain]
        if can_count:
            choices.append(count())
        if can_read:
            choices.append(replica())
        if policy == "random":
            return _mix("random", [(1 / len(choices), v) for v in choices])
        return max(choices, key=_rank)

    results = {
        k: solve(prior, 1, False, 0, k)
        for k in ("answer", "verify", "replica_first", "abstain", "random", "optimal")
    }
    # Only compare fixed plans that fit in *every* world, regardless of the prior.
    # The optimal policy above can instead adjust its continuation after each call.
    _, count_min, replica_min = _limits(check_cost)
    plans = [results["answer"]]
    if budget >= count_min:
        plans.append(results["verify"])
    results["cost_aware"] = max(plans, key=_rank)
    if budget >= replica_min:
        plans.append(results["replica_first"])
    results["adaptive_plus"] = max(plans, key=_rank)
    return results


def _rank(v: Value) -> tuple[float, float]:
    """Resolve floating-point ties by cheaper cost, then declaration order."""
    return round(v.utility, 12), -round(v.cost, 12)


def run(out: Path, budgets=STRESS_CAPS, penalty=DEFAULT_PENALTY, recoverability=0.7):
    """Export the normal budget tiers and a separate fixed-cap stress test."""
    if (
        len(budgets) != 3
        or any(type(b) is not int for b in budgets)
        or not 1 <= budgets[0] < budgets[1] < budgets[2]
    ):
        raise ValueError("pass three increasing positive budgets")
    if not 0 <= penalty <= 1 or not 0 <= recoverability <= 1:
        raise ValueError("penalty and recoverability must be in [0, 1]")
    out.mkdir(parents=True, exist_ok=True)
    _sweep(out, penalty, recoverability, caps=None)
    _sweep(out, penalty, recoverability, caps=budgets)


def _sweep(out, penalty, recoverability, caps):
    stress = caps is not None
    prefix = "stress_" if stress else ""
    sweep = "stress" if stress else "normal"
    panels = []
    titles = []
    with (out / f"{prefix}policies.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "sweep",
                "tier",
                "budget",
                "risk",
                "check_cost",
                "recoverability",
                "penalty",
                "reference_feasible",
                "count_first_feasible",
                "replica_first_feasible",
                "policy",
                "first_action",
                "expected_utility",
                "expected_cost",
                "success_rate",
                "regret",
            )
        )
        for i, (tier, slack) in enumerate(SLACK.items()):
            base = _limits(0)[0] + slack
            title = f"Fixed budget {caps[i]}" if stress else f"{tier.title()}     B = {base} + c"
            titles.append(title)
            grid = []
            for risk in RISK_GRID:
                row = []
                for c in COST_GRID:
                    budget = caps[i] if stress else base + c
                    flags = tuple(budget >= limit for limit in _limits(c))
                    context = (
                        sweep,
                        "fixed" if stress else tier,
                        budget,
                        risk,
                        c,
                        recoverability,
                        penalty,
                        *flags,
                    )
                    policies = evaluate(risk, c, budget, recoverability, penalty)
                    best = policies["optimal"]
                    row.append(best.action)
                    for name, v in policies.items():
                        metrics = (v.action, v.utility, v.cost, v.success, best.utility - v.utility)
                        writer.writerow((*context, name, *metrics))
                grid.append(row)
            panels.append(grid)
    _plot(out / f"{prefix}decision_boundary.png", panels, titles, penalty, recoverability, stress)


def _plot(path, panels, titles, penalty, recoverability, stress):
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
        "Fixed budgets   /   Stress test" if stress else "When is verification worth the cost?",
        weight="bold",
        size=19,
        color=ink,
    )
    fig.text(
        0.055,
        0.848,
        "SkepticRL   /   E0    •    Optimal action after 100 orders"
        f"    •    Recovery given a fault: {recoverability:.0%}    •    Cost penalty: {penalty:g}",
        color="#475c70",
        size=11,
    )
    fig.subplots_adjust(left=0.058, right=0.96, bottom=0.20, top=0.735, wspace=0.20)
    for i, (axis, grid, title) in enumerate(zip(fig.subplots(1, 3), panels, titles)):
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
        axis.set_title(title, weight="bold", loc="left", pad=10, color=ink)
        axis.set_xlabel("Count cost (c)", labelpad=6, color=ink)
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
    parser.add_argument(
        "--budgets", nargs=3, type=int, default=STRESS_CAPS, help="fixed caps for stress only"
    )
    parser.add_argument(
        "--penalty", type=float, default=DEFAULT_PENALTY, help="analytical cost weight in [0, 1]"
    )
    parser.add_argument("--recoverability", type=float, default=0.7)
    args = parser.parse_args()
    try:
        run(**vars(args))
    except ValueError as e:
        parser.error(str(e))
    print(f"Wrote normal and stress CSVs and decision maps to {args.out}")


if __name__ == "__main__":
    main()
