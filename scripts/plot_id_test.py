"""Draw the five-policy ID Test results from the verified public aggregate."""

import argparse
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUTPUT = Path(__file__).resolve().parents[1] / "docs/images/id_test.png"
INK, MUTED, GRID = "#162F48", "#475C70", "#D9E3EB"
TEAL, RUST, BLUE = "#087174", "#AD4620", "#1C5F94"
CHECKS = LinearSegmentedColormap.from_list("checks", ["#EFF5F7", "#075E65"])
POLICIES = (
    ("base", "Base", MUTED),
    ("full", "Full 238", BLUE),
    ("selective", "Selective 238", MUTED),
    ("paired_step_3", "Paired GRPO (step 3)", RUST),
    ("adaptive_plus", "Adaptive+", TEAL),
)


def _utility_axis(fig):
    axis = fig.add_axes((0.501, 0.317, 0.146, 0.366))
    axis.set_ylim(len(POLICIES) - 0.5, -0.5)
    axis.set_xlim(0.47, 0.86)
    axis.set_xticks([0.5, 0.6, 0.7, 0.8])
    axis.set_yticks([])
    axis.spines[:].set_visible(False)
    axis.set_facecolor("none")
    axis.tick_params(length=0, pad=7, labelsize=9.5, colors=MUTED)
    axis.grid(axis="x", color=GRID, lw=0.8)
    return axis


def _contrast(pair, metric):
    def signed(value):
        return (f"{value:+.4f}" if metric == "expected_utility" else f"{value * 100:+.1f}").replace(
            "-", "−"
        )

    lo, hi = pair["ci95"][metric]
    return f"{signed(pair['delta'][metric])}   [{signed(lo)}, {signed(hi)}]"


def plot(report):
    arms = report["arms"]
    n = report["dataset"]["n"]
    groups = report["dataset"]["groups"]
    deployment = report["dataset"]["tracks"]["deployment"]
    histories = report["cohort"]["risk_histories"]
    pair = next(p for p in report["pairs"] if p["left"] == "full" and p["right"] == "paired_step_3")
    full, paired = arms["full"], arms["paired_step_3"]
    cost_change = paired["sampled_mean_cost"] / full["sampled_mean_cost"] - 1
    extra = sum(x["success"] for x in paired["risk_bands"].values()) - sum(
        x["success"] for x in full["risk_bands"].values()
    )
    lo, hi = pair["ci95"]["expected_utility"]
    uncertainty = (
        "The 95% interval for the utility difference includes zero." if lo <= 0 <= hi else ""
    )
    fig = Figure(figsize=(14, 8), dpi=160, facecolor="white")

    def label(x, y, text, size=11, color=INK, *, bold=False, align="left"):
        fig.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            color=color,
            weight="bold" if bold else "normal",
            size=size,
        )

    def rule(y):
        fig.add_artist(Line2D([0.035, 0.965], [y, y], color=GRID, lw=1))

    label(0.035, 0.952, "SKEPTICRL    /    ID TEST", 10, TEAL, bold=True)
    label(
        0.965,
        0.952,
        "Qwen3-4B with greedy decoding   •   Adaptive+ rule reference",
        10,
        MUTED,
        align="right",
    )
    label(
        0.035,
        0.884,
        f"Paired GRPO solved {pair['wins'] - pair['losses']:,} more tasks than Full 238",
        21,
        bold=True,
    )
    label(
        0.035,
        0.829,
        f"Across {deployment:,} deployment tasks, GRPO gained {extra:,} successes at "
        f"{cost_change:.1%} higher tool cost. {uncertainty}",
        12,
        MUTED,
    )
    rule(0.788)
    label(0.035, 0.745, "Policy", 11, bold=True)
    for x, title, sub in (
        (0.249, "Success", f"{n:,} tasks"),
        (0.344, "All three", f"{groups:,} triplets"),
        (0.439, "Mean cost", "Deployment"),
        (0.605, "Deployment utility", f"{deployment:,} tasks  •  95% CI"),
        (0.846, "Check rate by stated risk", f"{histories:,} paired histories"),
    ):
        label(x, 0.751, title, 11, bold=True, align="center")
        label(x, 0.718, sub, 9.5, MUTED, align="center")
    rule(0.692)
    utility = _utility_axis(fig)
    for row, (key, name, color) in enumerate(POLICIES):
        arm = arms[key]
        y = utility.transData.transform((0, row))[1] / fig.bbox.height
        if key in ("full", "paired_step_3"):
            tint = "#F0F6FB" if key == "full" else "#FFF2EB"
            fig.add_artist(Rectangle((0.028, y - 0.034), 0.688, 0.068, fc=tint, zorder=-1))
        label(0.035, y, name, 11, color, bold=True)
        for x, value in (
            (0.249, f"{arm['success_rate']:.1%}"),
            (0.344, f"{arm['pdsr']:.1%}"),
            (0.439, f"{arm['sampled_mean_cost']:.2f}"),
        ):
            label(x, y, value, 11.5, color, align="center")
        point = arm["expected_utility"]
        lo, hi = arm["ci95"]["expected_utility"]
        utility.errorbar(
            point,
            row,
            xerr=[[point - lo], [hi - point]],
            color=color,
            fmt="o",
            ms=6,
            lw=2,
            capsize=4,
            capthick=1.6,
        )
        label(0.707, y, f"{point:.3f}", 11.5, color, bold=True, align="right")
        for i, level in enumerate(report["risk"][key]["by_risk"]):
            x = 0.768 + i * 0.078
            rate = level["rate"]
            fig.add_artist(Rectangle((x - 0.037, y - 0.034), 0.074, 0.068, fc=CHECKS(rate)))
            label(
                x, y, f"{rate:.1%}", 11, "white" if rate > 0.6 else INK, bold=True, align="center"
            )
            if row == 0:
                label(x, 0.292, f"{level['failure_rate']:.0%} risk", 9.5, MUTED, align="center")
    rule(0.256)
    label(0.035, 0.215, "Paired GRPO (step 3) − Full 238", 12.5, bold=True)
    label(
        0.965,
        0.215,
        f"Paired 95% intervals from {report['resamples']:,} bootstrap draws"
        "   •   pp = percentage points",
        10,
        MUTED,
        align="right",
    )
    for x, title, metric in (
        (0.035, "Success (pp)", "success_rate"),
        (0.333, "Complete triplets (pp)", "pdsr"),
        (0.646, "Deployment utility", "expected_utility"),
    ):
        label(x, 0.158, title, 10, MUTED)
        label(
            x,
            0.117,
            _contrast(pair, metric),
            12.5,
            RUST if metric == "expected_utility" else INK,
            bold=True,
        )
    rule(0.079)
    label(
        0.035,
        0.039,
        "Triplets require success on clean, recovery and refusal tasks. "
        "The risk panel scores only the next action after a fixed scan and is excluded from utility.",
        9.7,
        MUTED,
    )
    return fig


def main():
    from audit_id_test import load_public

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Destination PNG file")
    args = parser.parse_args()
    fig = plot(load_public()["report"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format="png")


if __name__ == "__main__":
    main()
