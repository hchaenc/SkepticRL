"""Plot fixed-policy uncertainty from the public Week 4B.4D aggregates."""

import json
from pathlib import Path

from matplotlib.figure import Figure

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED = "#162F48", "#475C70"
ARMS = (("a", "A    Natural order", "#0A7777"), ("b", "B    Extra low-risk tasks", "#B54F22"))


def main():
    report = json.loads((DOCS / "data/grpo-short-audit.json").read_bytes())
    if report["schema"] != "orders-grpo-short-audit-v1" or report["bootstrap"]["pairs"] != 32:
        raise ValueError("Expected the paired Train comparison")
    fig = Figure(figsize=(11.2, 5.5), dpi=150, facecolor="white")
    fig.text(
        0.045,
        0.905,
        "The first GRPO update moved both risk levels together",
        color=INK,
        weight="bold",
        size=17,
    )
    fig.text(
        0.045,
        0.835,
        "Change in check log odds from Full 238   /   32 paired Train histories   /   128 attempts per arm",
        color=MUTED,
        size=10.5,
    )
    ax = fig.add_axes((0.232, 0.219, 0.522, 0.516))
    ax.axvline(0, color="#8198AC", lw=1.3)
    ax.set_xlim(-0.7, 0.7)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    ax.set_yticks([3, 2, 1, 0], ["1% risk", "80% risk", "Mean of both", "Gap (80% − 1%)"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelsize=10, colors=INK)
    ax.grid(axis="x", color="#E2EAF0", lw=0.8)
    ax.axhspan(-0.45, 0.45, color="#F1F5F8", zorder=-1)
    for i, (key, name, color) in enumerate(ARMS):
        changes = report["arms"][key]["first_update"]["log_odds_change_vs_full"]
        fig.text(0.045 + 0.207 * i, 0.751, name, weight="bold", size=10.5, color=color)
        for j, metric in enumerate(("low", "high", "midpoint", "gap")):
            row = changes[metric]
            point, (lo, hi) = row["mean"], row["ci95"]
            y = 3 - j + (0.17 if i == 0 else -0.17)
            ax.plot([lo, hi], [y, y], color=color, lw=2.6, solid_capstyle="round")
            ax.plot(point, y, "o" if i == 0 else "s", color=color, ms=7, mec="white", mew=0.8)
            ax.text(
                1.045,
                y,
                f"{point:+.3f}  [{lo:+.3f}, {hi:+.3f}]",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                family="monospace",
                size=9,
            )
    fig.text(0.777, 0.751, "Change  [95% interval]", weight="bold", color=INK, size=10)
    fig.text(
        0.045,
        0.084,
        "Both intervals for the change in the risk gap include zero.",
        color=INK,
        size=10.5,
        weight="bold",
    )
    fig.text(
        0.045,
        0.035,
        "Paired bootstrap over histories with fixed models. Intervals exclude variation across training runs.",
        color=MUTED,
        size=9.5,
    )
    fig.savefig(DOCS / "images/grpo_short.png")


if __name__ == "__main__":
    main()
