"""Render the release figures from the public aggregate snapshot, entirely offline."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK = "#152f43"
SUBTLE = "#476072"
TEAL = "#08766a"
MUTED = "#dfe9ee"


def _heading(fig, title, subtitle):
    fig.text(0.035, 0.905, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.035, 0.83, subtitle, fontsize=11, color=SUBTLE)


def smoke(data):
    groups = data["smoke"]
    arms = ("Base", "A", "B", "AB", "C", "D")
    labels = ("Original", "Pagination", "Tool guidance", "Both changes", "Expanded", "Thinking")
    prompts = ("standard", "verify", "double_pass")
    counts = [[groups[p][a]["counts"]["success_rate"]["numerator"] for p in prompts] for a in arms]
    n = groups["standard"]["Base"]["n"]
    fig = plt.figure(figsize=(10.4, 4.7))
    _heading(
        fig,
        "Qwen3-4B   /   Dev Smoke",
        f"Successful decisions out of {n} shared tasks per cell. Each turn allows 512 tokens.",
    )
    ax = fig.add_axes((0.31, 0.055, 0.66, 0.65))
    palette = LinearSegmentedColormap.from_list("solved", ["#edf3f6", "#63b7b0", "#004d48"])
    ax.imshow(counts, cmap=palette, aspect="auto", vmin=0, vmax=n, interpolation="nearest")
    ax.set_xticks(range(3), ["Standard", "Verify", "Double pass"])
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.tick_params(length=0, pad=9, labelsize=11, colors=SUBTLE)
    ax.spines[:].set_visible(False)
    for i, (arm, label) in enumerate(zip(arms, labels, strict=True)):
        ax.text(-1.75, i, arm, va="center", weight="bold", color=TEAL if arm == "AB" else INK)
        ax.text(-1.44, i, label, va="center", fontsize=11, color=INK)
        for j, value in enumerate(counts[i]):
            ax.text(
                j,
                i,
                str(value),
                va="center",
                ha="center",
                fontsize=13,
                weight="bold",
                color=INK if value <= 0.7 * n else "white",
            )
        ax.axhline(i + 0.5, color="white", lw=3)
    for j in (0.5, 1.5):
        ax.axvline(j, color="white", lw=3)
    return fig


def pilot(data):
    arms = ("A", "B", "AB")
    cohort = data["deployment"]
    fig = plt.figure(figsize=(10.4, 4))
    _heading(
        fig,
        "Qwen3-4B   /   Where the Pilot gains came from",
        "Standard prompt on 50 risk-sampled tasks. Each bar shows the success rate within a group.",
    )
    for left, group, name in [(0.245, "clean", "Normal"), (0.64, "fault", "Tool fault")]:
        n = cohort["AB"][group]["n"]
        ax = fig.add_axes((left, 0.17, 0.32, 0.51))
        ax.set_title(f"{name}  ·  {n} tasks", color=INK, size=12, weight="bold", loc="left", pad=8)
        ax.set_xlim(0, 1.30)
        ax.set_ylim(2.5, -0.5)
        ax.set_yticks([])
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.tick_params(colors=SUBTLE, length=0, labelsize=10, pad=6)
        ax.spines[:].set_visible(False)
        for i, arm in enumerate(arms):
            count = cohort[arm][group]["successes"]
            ax.barh(i, 1, color=MUTED, height=0.43)
            ax.barh(i, count / n, color=TEAL if arm == "AB" else "#486d8a", height=0.43)
            ax.text(1.06, i, f"{count}/{n}", color=INK, fontsize=11, va="center", weight="bold")
            if group == "clean":
                label = ("A    Pagination", "B    Tool guidance", "AB  Both changes")[i]
                ax.text(-0.85, i, label, va="center", fontsize=11, color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/data/qwen3-dev.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    data = json.loads(args.data.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, render in (("smoke", smoke), ("pilot", pilot)):
        fig = render(data)
        fig.savefig(args.out / f"qwen3_{name}.png", dpi=160, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
