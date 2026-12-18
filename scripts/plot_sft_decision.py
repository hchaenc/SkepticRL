"""Plot first-decision fit and generalization using the public audit summary."""

import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, GRID = "#162F48", "#475C70", "#DFE8EE"
TEAL, RUST = "#0A7777", "#B54F22"
POLICIES = (("checked", "Full 238", RUST, "o"), ("teacher_checked", "Adaptive+", TEAL, "s"))


def _standardized(summary):
    """Separate original and edited 1% prefixes before weighting by Dev page counts."""
    train = summary["train"]
    original = train["natural_clean"]["by_risk"]["0.01"]["by_pages"]
    paired = train["paired"]["by_risk"]["0.01"]["by_pages"]
    dev = summary["dev"]["paired"]["by_risk"]["0.01"]["by_pages"]
    pages = ("1", "2", "3")
    weights = [dev[p]["n"] for p in pages]
    if weights != [3, 171, 175]:
        raise ValueError("Unexpected Dev page counts")
    edited = {
        p: {k: paired[p][k] - original[p][k] for k in ("n", "checked", "teacher_checked")}
        for p in pages
    }
    groups = (original, edited, dev)
    sizes = [sum(group[p]["n"] for p in pages) for group in groups]
    if sizes != [108, 836, 349]:
        raise ValueError("Unexpected clean cohorts")
    rates = {
        key: [
            sum(dev[p]["n"] * group[p][key] / group[p]["n"] for p in pages) / sum(weights)
            for group in groups
        ]
        for key, *_ in POLICIES
    }
    return sizes, rates


def main():
    summary = json.loads((DOCS / "data/sft-decision-audit.json").read_bytes())["summary"]
    train = summary["train"]["natural"]
    risks = sorted((float(k), v["overall"]) for k, v in train["by_risk"].items())
    sizes, rates = _standardized(summary)
    low = train["by_risk"]["0.01"]["overall"]
    fig = Figure(figsize=(12, 5.9), dpi=150, facecolor="white")
    fig.text(
        0.04,
        0.91,
        "Full checked more than Adaptive+ on low-risk Train inputs",
        color=INK,
        weight="bold",
        size=17,
    )
    fig.text(
        0.04,
        0.845,
        "Share of first decisions with a valid evidence receipt   /   Standard prompt   /   Greedy decoding",
        color=MUTED,
        size=10.5,
    )
    fig.text(0.04, 0.745, "Original Train inputs", color=INK, weight="bold", size=12)
    fig.text(
        0.04,
        0.69,
        f"{train['overall']['n']:,} supervised choices grouped by stated risk",
        color=MUTED,
        size=10,
    )
    fig.text(0.583, 0.745, "Clean histories at 1% risk", color=INK, weight="bold", size=12)
    fig.text(0.583, 0.69, "Each group weighted to match the Dev page mix", color=MUTED, size=10)

    raw = fig.add_axes((0.086, 0.255, 0.445, 0.38))
    matched = fig.add_axes((0.628, 0.255, 0.336, 0.38))
    for ax in (raw, matched):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0, pad=8, labelsize=10, colors=MUTED)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    raw.set_xticks(range(len(risks)), [f"{risk * 100:g}%" for risk, _ in risks])
    raw.set_xlim(-0.45, len(risks) - 0.65)
    for i, (key, name, color, marker) in enumerate(POLICIES):
        raw.plot(
            [r[key] / r["n"] for _, r in risks],
            label=name,
            color=color,
            marker=marker,
            ms=7.5,
            mec="white",
            lw=2.3,
            ls="--" if i else "-",
        )
        bars = matched.bar([j + (i - 0.5) * 0.37 for j in range(3)], rates[key], 0.33, color=color)
        matched.bar_label(
            bars,
            [f"{v:.1%}" for v in rates[key]],
            padding=5,
            color=color,
            size=10,
            weight="bold",
        )
    raw.legend(
        loc="center right",
        bbox_to_anchor=(0.963, 0.92),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        labelcolor="linecolor",
        columnspacing=1.1,
        handletextpad=0.5,
        handlelength=2,
        borderaxespad=0,
        prop={"weight": "bold", "size": 10.5},
    )
    matched.set_xlim(-0.56, 2.56)
    labels = ("Original Train", "Edited Train", "Dev")
    matched.set_xticks(range(3), [f"{name}\n(n = {n})" for name, n in zip(labels, sizes)])
    fig.text(
        0.04,
        0.09,
        f"At 1% risk, Full checked {low['checked']}/{low['n']} original Train inputs and Adaptive+ checked "
        f"{low['teacher_checked']}/{low['n']}. They differed on {low['extra'] + low['missed']} inputs.",
        color=INK,
        weight="bold",
        size=10.5,
    )
    fig.text(
        0.04,
        0.04,
        "Edited Train changes only the risk value. Dev includes 3 one-page, 171 two-page and 175 three-page histories.",
        color=MUTED,
        size=9.5,
    )
    fig.savefig(DOCS / "images/sft_decision.png")


if __name__ == "__main__":
    main()
