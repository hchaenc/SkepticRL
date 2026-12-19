"""Redraw the 4D Dev comparison from the public aggregate, without model or task files."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, GRID = "#162F48", "#475C70", "#DFE8EE"
TEAL, RUST = "#0A7777", "#B54F22"
MODELS = (
    ("full", "Full 238", INK),
    ("continued_full", "Continued ×1", RUST),
    ("decision_weighted", "Weighted ×10", TEAL),
)


def _delta(contrast, key, multiplier, digits):
    value = contrast["delta"][key]
    lo, hi = contrast["ci95"][key]
    v, a, b = (f"{multiplier * x:+.{digits}f}".replace("-", "−") for x in (value, lo, hi))
    return f"{v}   [{a}, {b}]"


def plot(response, limit):
    risk = response["risk"]
    if {v["tasks"] for v in risk.values()} != {349}:
        raise ValueError("Expected 349 paired Dev histories")
    contrasts = {(c["left"], c["right"]): c for c in response["contrasts"]}
    fig = Figure(figsize=(12, 6.2), dpi=150, facecolor="white")
    fig.text(
        0.035,
        0.911,
        "At 1% risk, weighting cut the net increase from 66 to 45 checks",
        color=INK,
        weight="bold",
        size=17,
    )
    fig.text(
        0.035,
        0.849,
        "Both arms ran for 48 more updates from Full 238. Only the weight on the first discretionary tool choice changed.",
        color=MUTED,
        size=11,
    )
    left = fig.add_axes((0.188, 0.393, 0.342, 0.32))
    right = fig.add_axes((0.614, 0.393, 0.34, 0.32))
    for ax, header, sub in (
        (left, "Checks at 1% risk", "Greedy first decisions with evidence"),
        (right, "Response to risk (G)", "Mean check log odds at 80% minus 1%"),
    ):
        x = ax.get_position().x0
        fig.text(x, 0.755, header, color=INK, weight="bold", size=12.5)
        fig.text(x, 0.715, sub, color=MUTED, size=10)
        ax.set_ylim(2.55, -0.55)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
        ax.grid(axis="x", color=GRID)
        ax.set_yticks([])
    left.set_xlim(0, 1)
    left.set_xticks([0, limit, 0.6, 0.9], ["0%", f"{limit:.0%} limit", "60%", "90%"])
    right.set_xlim(0, 2.15)
    right.set_xticks([0, 0.5, 1, 1.5, 2])
    for y, (key, name, color) in enumerate(MODELS):
        row = risk[key]
        left.text(-0.45, y, name, color=color, va="center", size=11, weight="bold")
        rate = row["checked_low"]
        left.barh(y, rate, height=0.42, color=color)
        left.text(
            rate + 0.025,
            y,
            f"{rate:.1%}",
            va="center",
            color=color,
            weight="bold",
            size=11,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1},
        )
        gap = row["log_odds_gap"]
        lo, hi = row["intervals"]["log_odds_gap"]
        right.hlines(y, 0, gap, color=color, alpha=0.18, lw=3)
        right.errorbar(
            gap,
            y,
            xerr=[[gap - lo], [hi - gap]],
            color=color,
            fmt="o",
            ms=7,
            capsize=6,
            capthick=1.5,
            lw=2,
        )
        right.text(
            hi + 0.05,
            y,
            f"{gap:.3f}",
            va="center",
            color=color,
            weight="bold",
            size=11,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1},
        )
    left.axvline(limit, color=MUTED, lw=1.15, ls="--", zorder=2, ymax=0.96)
    for y in range(3):
        left.vlines(limit, y - 0.21, y + 0.21, color="white", lw=1.1, ls="--")
    for x, title in ((0.035, "Paired change"), (0.28, "Checks at 1% (pp)"), (0.614, "Change in G")):
        fig.text(x, 0.265, title, size=10.5, color=MUTED, weight="bold")
    for y, key, label in [
        (0.204, "continued_full", "×10 minus ×1"),
        (0.146, "full", "×10 minus Full 238"),
    ]:
        c = contrasts[key, "decision_weighted"]
        fig.text(0.035, y, label, size=11, color=INK)
        fig.text(0.28, y, _delta(c, "checked_low", 100, 1), size=11, color=INK, weight="bold")
        fig.text(0.614, y, _delta(c, "log_odds_gap", 1, 3), size=11, color=INK, weight="bold")
    fig.text(
        0.035,
        0.048,
        "349 paired Dev histories  /  95% bootstrap intervals over histories  /  One training seed  /  pp = percentage points",
        size=9.5,
        color=MUTED,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DOCS / "images")
    args = parser.parse_args()
    data = json.loads((DOCS / "data/decision-sft-dev.json").read_bytes())
    plan = json.loads((DOCS / "data/decision-sft-plan.json").read_bytes())
    fig = plot(data["response"], plan["evaluation"]["low_check_max"])
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "decision_sft.png")


if __name__ == "__main__":
    main()
