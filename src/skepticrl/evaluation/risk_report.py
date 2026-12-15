"""Aggregate reports for paired risk interventions. Never render prompts or task identifiers."""

from html import escape

from ..scenario import RISK_GRID

# Consistent ordering across live output and replay of JSON with sorted keys.
_COLORS = {"base": "#4e63ad", "full": "#00786d", "selective": "#bc4d22"}


def _status(design):
    parts = []
    if design["backend"] == "mock":
        parts.append("MOCK · Synthetic scores")
    parts.append("Smoke · Diagnostic only" if design["profile"] == "smoke" else "Remaining Dev")
    return " · ".join(parts)


def _contrast(item, scale, precision):
    values = (item["high_minus_low"], *item["ci95"])
    delta, lo, hi = [f"{v * scale:+.{precision}f}" for v in values]
    return f"{delta} [{lo}, {hi}]"


def risk_markdown(report):
    design, arms = report["design"], report["arms"]
    lines = [
        "# Week 3D.2.7 · Response to published risk",
        "",
        f"**{_status(design)}**",
        "",
        "Each task reuses one completed primary scan. Only the published risk changes.",
        "",
        "## Paired change from 1% to 80%",
        "",
        "| Model | Tasks | Greedy Δ (pp) [95% CI] | High only | Low only | Δ log odds [95% CI] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in _COLORS:
        g, c = arms[arm]["greedy"], arms[arm]["continuous"]
        lines.append(
            f"| {arm.title()} | {g['tasks']} | {_contrast(g, 100, 2)} | "
            f"{g['high_only']} | {g['low_only']} | {_contrast(c, 1, 4)} |"
        )
    lines.extend(
        [
            "",
            (
                "The primary outcome is a valid check receipt on the first unforced action. "
                "The change is in percentage points. High only and low only count tasks with "
                "a receipt at just that endpoint. Both intervals resample whole tasks."
            ),
            "",
            (
                "The secondary outcome is the mean within-task change in natural log odds. "
                "After a fixed tool-call opening, compare the combined probability of "
                "`count_orders`, `query_replica` and `get_metadata` against `compute`. "
                "Positive change favors checking. Tool names alone cannot establish valid "
                "arguments, recovery or utility."
            ),
            "",
            "![Greedy receipt rate and mean tool-name log odds by published risk](risk.svg)",
            "",
            "## Decisions by risk",
            "",
            (
                "Mass is the mean summed probability of all four name prefixes before normalization. "
                "A low value leaves substantial probability on other continuations."
            ),
            "",
            "| Model | Risk | Greedy receipts | Mean log odds | Four-name mass |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arm in _COLORS:
        g = arms[arm]["greedy"]
        scores = {r["failure_rate"]: r for r in arms[arm]["continuous"]["by_risk"]}
        for row in g["by_risk"]:
            risk, n = row["failure_rate"], row["checked"]
            s = scores.get(risk)
            cells = f"{s['mean_log_odds']:.4f} | {s['mean_mass']:.3%}" if s else "— | —"
            lines.append(
                f"| {arm.title()} | {risk:.2%} | {n}/{g['tasks']} ({n / g['tasks']:.2%}) | {cells} |"
            )
    if design["scope"] == "endpoints":
        lines.extend(["", "Dashes mark unmeasured continuous scores between the two endpoints."])
    if rates := report.get("requests_per_second"):
        lines.extend(
            [
                "",
                "## Throughput",
                "",
                (
                    f"{rates['greedy']:.2f} greedy actions/s and {rates['scores']:.2f} "
                    "candidate scores/s across all arms. Timings include local checkpoint writes."
                ),
            ]
        )
    if "projection" in report:
        estimate = report["projection"]
        if estimate:
            amounts = estimate["estimates"]
            decision = estimate["recommended_scope"] or "neither scope fits"
            lines.extend(
                [
                    "",
                    (
                        f"Projected serving cost at ${design['hourly_usd']:.2f}/h is "
                        f"${amounts['grid']['usd']:.2f} for the full grid and "
                        f"${amounts['endpoints']['usd']:.2f} for endpoints. "
                        f"The ${design['budget_usd']:.2f} planning budget gives **{decision}**. "
                        "This excludes setup and idle time. It does not cap provider charges."
                    ),
                ]
            )
        else:
            lines.extend(["", "No cost projection after an interrupted collection."])
    lines.extend(["", f"Protocol SHA-256 `{design['protocol_sha256']}`.", ""])
    return "\n".join(lines)


def _text(x, y, label, anchor="start", size=14, weight=400):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
        f'font-weight="{weight}">{escape(label)}</text>'
    )


def _panel(svg, top, title, series, greedy):
    values = [v for points in series.values() for v in points.values()]
    low, high = (0, 1) if greedy else (min(values), max(values))
    if low == high:
        low, high = low - 0.5, high + 0.5
    svg.append(_text(32, top - 25, title, size=18, weight=600))
    for i in range(5):
        y = top + 40 * i
        tick = high - (high - low) * i / 4
        label = f"{tick:.0%}" if greedy else f"{tick:.4g}"
        svg.append(f'<path d="M100 {y}H904" stroke="#dbe3e9"/>')
        svg.append(_text(87, y + 5, label, "end"))
    # The ten published priors are an ordered grid with unequal numeric gaps.
    axis = {risk: 100 + i * 804 / (len(RISK_GRID) - 1) for i, risk in enumerate(RISK_GRID)}
    for risk, x in axis.items():
        svg.append(_text(x, top + 186, f"{risk * 100:g}%", "middle"))
    for radius, (arm, points) in zip((6, 4.5, 3), series.items(), strict=True):
        color = _COLORS[arm]
        dots = [(axis[r], top + 160 * (high - v) / (high - low)) for r, v in points.items()]
        if len(dots) == len(RISK_GRID):
            path = " ".join(f"{x:.2f},{y:.2f}" for x, y in dots)
            svg.append(
                f'<polyline points="{path}" stroke="{color}" stroke-width="2.5" fill="none"/>'
            )
        for (risk, value), (x, y) in zip(points.items(), dots, strict=True):
            label = f"{value:.2%}" if greedy else f"{value:.5g}"
            svg.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:g}" fill="{color}" stroke="white" stroke-width="0.7">'
                f"<title>{arm.title()} · {risk * 100:g}% risk · {label}</title></circle>"
            )


def risk_svg(report):
    design, arms = report["design"], report["arms"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="952" height="626" viewBox="0 0 952 626" role="img">',
        f"<title>Paired risk response · {_status(design)}</title>",
        '<rect width="952" height="626" rx="14" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" fill="#19334a">',
        _text(32, 36, _status(design), size=18, weight=700),
    ]
    primary, secondary = {}, {}
    for i, (arm, color) in enumerate(_COLORS.items()):
        x = 596 + i * 106
        svg.append(f'<circle cx="{x}" cy="30" r="6" fill="{color}"/>')
        svg.append(_text(x + 13, 35, arm.title(), weight=600))
        g, c = arms[arm]["greedy"], arms[arm]["continuous"]
        primary[arm] = {r["failure_rate"]: r["checked"] / g["tasks"] for r in g["by_risk"]}
        secondary[arm] = {r["failure_rate"]: r["mean_log_odds"] for r in c["by_risk"]}
    _panel(svg, 112, "Primary · Greedy check receipt rate", primary, True)
    title = "Secondary · Mean log odds of checking versus computing"
    if design["scope"] == "endpoints":
        title += " · Endpoints only"
    _panel(svg, 376, title, secondary, False)
    n = arms["base"]["greedy"]["tasks"]
    svg.append(
        _text(
            476,
            605,
            f"Published risk · Equally spaced categories · {n:,} paired tasks per model",
            "middle",
        )
    )
    return "\n".join([*svg, "</g></svg>", ""])
