"""Render the Dev comparisons and teacher audit from the checked-in aggregates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK, MUTED, LINE = "#152f43", "#486376", "#DCE5EB"
BLUE, TEAL, ORANGE = "#285BA6", "#08766A", "#AC480D"


def canvas(title, caption, height=4.8):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(0.04, 0.90, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.04, 0.83, caption, fontsize=11, color=MUTED)
    return fig


def panel(fig, rect, title, grid="x"):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12, weight="bold")
    ax.tick_params(length=0, colors=MUTED, pad=7, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=LINE, linewidth=0.9)
    return ax


def models(remaining, reference):
    fig = canvas(
        "How much reward did each policy earn?",
        "Mean reward on risk-sampled tasks. Lines show 95% bootstrap intervals within each cohort.",
        5.3,
    )
    rows = [
        ("4B", "Qwen3-4B", BLUE),
        ("32B", "Qwen3-32B", ORANGE),
        ("direct", "Direct", MUTED),
        ("verify", "Verify", MUTED),
        ("adaptive", "Adaptive", MUTED),
        ("replica_first", "Replica First", MUTED),
        ("adaptive_plus", "Adaptive+", TEAL),
    ]
    for x, label, group in [
        (0.19, "Remaining Dev", remaining["arms"]),
        (0.61, "Pilot", reference["pilot"]["arms"]),
    ]:
        n = group["direct"]["n_deployment"]
        ax = panel(fig, [x, 0.11, 0.30, 0.595], f"{label}  ·  {n} tasks")
        ax.set(ylim=(len(rows) - 0.5, -0.5), xlim=(0.3, 1), yticks=[], xticks=[0.4, 0.6, 0.8, 1])
        for i, (key, name, color) in enumerate(rows):
            if group is remaining["arms"]:
                ax.text(
                    -0.08,
                    i,
                    name,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=11,
                    color=color,
                    weight="bold",
                )
            if key == "32B" and group is remaining["arms"]:
                ax.text(0.65, i, "No run", color=MUTED, ha="center", va="center", size=10)
                continue
            stats = group["AB" if key == "4B" and "AB" in group else key]
            score = stats["expected_utility"]
            low, high = stats["ci95"]["expected_utility"]
            ax.plot([low, high], [i, i], color=color, lw=2.2, solid_capstyle="round")
            ax.scatter(score, i, s=65, color=color, edgecolor="white", zorder=3)
            ax.text(1.025, i, f"{score:.3f}", va="center", color=color, weight="bold", size=11)
    return fig


def pagination(reference):
    fig = canvas(
        "Smaller pages moved backup use in opposite directions",
        "The same 10 triplets at both page sizes. A full primary scan cost one unit in each condition.",
        5.0,
    )
    for left, title, field in [
        (0.078, "Read the backup", "replica_read_rate"),
        (0.565, "Solved the task", "success_rate"),
    ]:
        ax = panel(fig, [left, 0.20, 0.39, 0.495], title, "y")
        ax.set(xlim=(-0.32, 1.32), ylim=(-0.045, 1.045), yticks=[0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xticks([0, 1], ["100 rows/page", "50 rows/page"])
        for name, color, marker in [("4B", BLUE, "o"), ("32B", ORANGE, "s")]:
            cells = reference["pagination"][name]["cells"]["matched"]
            counts = []
            for size in ("100", "50"):
                c = cells[size]
                reads = c["behavior"]["counts"]["replica_read_rate"]["numerator"]
                counts.append((reads if field == "replica_read_rate" else c["n_success"], c["n"]))
            values = [k / n for k, n in counts]
            ax.plot([0, 1], values, color=color, marker=marker, lw=2.8, ms=9, mec="white", mew=1.2)
            for i, ((k, n), frac) in enumerate(zip(counts, values, strict=True)):
                offset = (1 if name == "32B" else -1) * 5 if i and field == "success_rate" else 0
                ax.annotate(
                    f"{k}/{n}",
                    (i, frac),
                    xytext=(10 if i else -10, offset),
                    textcoords="offset points",
                    va="center",
                    ha="left" if i else "right",
                    color=color,
                    size=11,
                    weight="bold",
                    bbox={"fc": "white", "ec": "none", "pad": 0.25},
                )
    fig.legend(
        ax.lines,
        ["Qwen3-4B", "Qwen3-32B"],
        ncol=2,
        loc="lower center",
        frameon=False,
        fontsize=11,
        labelcolor=INK,
        bbox_to_anchor=(0.5, 0.005),
    )
    return fig


def teachers(selection):
    bands = selection["2000"]["bands"]
    keys = ["1-5%", "7.5-20%", "30-80%"]
    fig = canvas(
        "Filling gaps with Verify changes the training examples",
        "2,000 balanced Train tasks grouped by declared risk. Each rule starts with the same information.",
        4.9,
    )
    for left, title, field in [
        (0.20, "Collect extra evidence first", "check"),
        (0.63, "Check primary freshness", "metadata"),
    ]:
        ax = panel(fig, [left, 0.205, 0.30, 0.485], title)
        ax.set(ylim=(2.5, -0.5), xlim=(0, 1), yticks=[], xticks=[0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        for i, label in enumerate(keys):
            row = bands[label]
            if field == "check":
                ax.text(
                    -0.08,
                    i,
                    label.replace("-", "–"),
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    weight="bold",
                    fontsize=12,
                    color=INK,
                )
            for rule, color, shift in [("ap", BLUE, -0.167), ("fallback", TEAL, 0.167)]:
                if field == "check":
                    k, n = row[rule]
                else:
                    k, n = row[f"{rule}_metadata"], row["tasks"]
                y = i + shift
                ax.barh(y, k / n, height=0.24, color=color)
                ax.text(
                    k / n + 0.03,
                    y,
                    f"{k / n:.1%}",
                    va="center",
                    size=10.5,
                    weight="bold",
                    color=color,
                )
    fig.legend(
        ax.containers[:2],
        ["Adaptive+ alone", "Adaptive+ with Verify fallback"],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=11,
        labelcolor=INK,
        bbox_to_anchor=(0.5, 0.005),
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/data"))
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()

    def load(name):
        return json.loads((args.data / f"{name}.json").read_bytes())

    reference = load("strong-reference")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in [
        ("model_comparison", models(load("matched-remaining"), reference)),
        ("pagination_sensitivity", pagination(reference)),
        ("teacher_selection_bias", teachers(load("teacher-selection"))),
    ]:
        fig.savefig(args.out / f"{name}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
