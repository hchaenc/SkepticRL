"""Render the two adaptive rules' first moves from a checked full Dev run."""

from collections import Counter
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch

from skepticrl.evaluation.runner import read_run
from skepticrl.scenario import RISK_GRID

ACTIONS = {
    "compute": ("Answer directly", "#C4E7E0"),
    "count_orders": ("Check count", "#107A7E"),
    "query_replica": ("Read replica", "#20355C"),
}


def main():
    _, rows = read_run(Path("artifacts/bench"), "dev", "all")
    counts = Counter(
        (r["policy"], r["risk"], r["first_move"]) for r in rows if r["track"] == "deployment"
    )
    fig = Figure(figsize=(11, 5.5), dpi=160, facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.975, bottom=0.23, top=0.72, wspace=0.21)
    ink = "#162F48"
    fig.text(
        0.045,
        0.91,
        "How does fault risk change the first decision?",
        color=ink,
        size=17,
        weight="bold",
    )
    fig.text(
        0.045,
        0.847,
        "Skeptic-Bench   /   Dev     •     50 tasks per risk level     •     Same orders and prices for both rules",
        color="#475C70",
        size=10.5,
    )
    for ax, name in zip(fig.subplots(1, 2), ("adaptive", "adaptive_plus"), strict=True):
        left = [0] * len(RISK_GRID)
        for action, (_, color) in ACTIONS.items():
            values = [counts[name, risk, action] for risk in RISK_GRID]
            ax.barh(range(len(RISK_GRID)), values, left=left, height=0.76, color=color)
            left = [offset + v for offset, v in zip(left, values, strict=True)]
        if set(left) != {50}:
            raise ValueError("Expected exactly 50 first decisions per Dev risk level")
        ax.set_yticks(range(len(RISK_GRID)), [f"{r * 100:g}%" for r in RISK_GRID])
        ax.set_xticks(range(0, 51, 10), [f"{v}%" for v in range(0, 101, 20)])
        ax.set_xlim(0, 50)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=ink)
        ax.set_title(name, loc="left", color=ink, weight="bold", size=12, pad=4)
        ax.set_xlabel("Share of tasks", color=ink, labelpad=6)
    fig.axes[0].set_ylabel("Published fault risk", color=ink)
    fig.legend(
        handles=[Patch(facecolor=color, label=label) for label, color in ACTIONS.values()],
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        labelcolor=ink,
    )
    fig.savefig("docs/images/dev_decisions.png")


if __name__ == "__main__":
    main()
