"""Plot the paired GRPO Train probes using only the published aggregate."""

import json
from pathlib import Path

from matplotlib.figure import Figure

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, GRID = "#162F48", "#475C70", "#DFE8EE"
TEAL, RUST = "#0A7777", "#B54F22"


def _line(ax, values, color, marker, offsets, label=None):
    ax.plot(range(4), values, color=color, marker=marker, lw=2.4, ms=8, mec="white", label=label)
    for step, value in enumerate(values):
        ax.annotate(
            f"{value:.3f}".replace("-", "−"),
            (step, value),
            xytext=(0, offsets[step]),
            textcoords="offset points",
            size=10,
            weight="bold",
            color=color,
            va="center",
            ha="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )


def main():
    report = json.loads((DOCS / "data/grpo-paired-audit.json").read_bytes())
    rows = report["continuous"][:4]
    if [r["phase"] for r in rows] != ["before", "step_1", "step_2", "step_3"]:
        raise ValueError("Expected the Full baseline and three paired updates")
    if any(r["pairs"] != 32 for r in rows):
        raise ValueError("Expected the fixed 32 paired Train histories")
    change = report["history_stats"]["change"]["gap"]["log_odds"]
    lo, hi = change["ci95"]
    fig = Figure(figsize=(11.2, 5.5), dpi=150, facecolor="white")
    fig.text(
        0.045,
        0.905,
        "The risk gap narrowed over three paired GRPO updates",
        color=INK,
        weight="bold",
        size=17,
    )
    fig.text(
        0.045,
        0.835,
        f"{rows[0]['pairs']} paired Train histories   /   Four candidate tool names   /   Temperature 1   /   One training run",
        color=MUTED,
        size=10.5,
    )
    odds = fig.add_axes((0.090, 0.223, 0.377, 0.474))
    gap = fig.add_axes((0.576, 0.223, 0.377, 0.474))
    for ax in (odds, gap):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0, pad=8, labelsize=10, colors=MUTED)
        ax.set_xlim(-0.30, 3.3)
        ax.set_xticks(range(4), ["Full 238", "Step 1", "Step 2", "Step 3"])
    fig.text(0.045, 0.745, "Mean check log odds", color=INK, weight="bold", size=11.5)
    odds.set_ylim(-0.48, 1.28)
    odds.set_yticks([-0.4, 0, 0.4, 0.8, 1.2])
    odds.axhline(0, color="#93A7B9", lw=1.2)
    _line(odds, [r["low"]["log_odds"] for r in rows], RUST, "s", [-16, -24, -24, -16], "1% risk")
    _line(odds, [r["high"]["log_odds"] for r in rows], TEAL, "o", [18, 14, 14, 14], "80% risk")
    odds.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.08),
        ncol=2,
        frameon=False,
        labelcolor="linecolor",
        columnspacing=1.3,
        handletextpad=0.5,
        handlelength=1.5,
        borderaxespad=0,
        borderpad=0,
        prop={"weight": "bold", "size": 10},
    )
    fig.text(
        0.536, 0.745, "Gap in log odds   /   80% minus 1% risk", color=INK, weight="bold", size=11.5
    )
    gap.set_ylim(0.60, 0.9)
    gap.set_yticks([0.60, 0.70, 0.80, 0.90])
    gap.axhline(rows[0]["delta_log_odds"], color="#93A7B9", lw=1.2, ls="--")
    _line(gap, [r["delta_log_odds"] for r in rows], INK, "D", [14, -16, 14, -16])
    fig.text(
        0.045,
        0.084,
        f"Step 3 minus Full 238     /     Change in gap   {change['mean']:+.3f}     /     95% paired interval   [{lo:+.3f}, {hi:+.3f}]".replace(
            "-", "−"
        ),
        color=INK,
        weight="bold",
        size=10.5,
    )
    fig.text(
        0.045,
        0.035,
        "The bootstrap resamples paired histories with fixed models. It excludes variation across training runs.",
        color=MUTED,
        size=9.5,
    )
    fig.savefig(DOCS / "images/grpo_paired.png")


if __name__ == "__main__":
    main()
