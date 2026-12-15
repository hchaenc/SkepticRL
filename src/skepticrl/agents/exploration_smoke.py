"""Paired smoke controls for sampling and end-to-end client throughput."""

import itertools
import json
from math import isfinite

from ..benchmark.store import digest, encode
from ..training.grpo_protocol import GRPO, ROLLOUTS

SMOKE_STUDY = {
    "serial": {"temperature": GRPO.temperature, "workers": 1},
    "primary4": {"temperature": GRPO.temperature, "workers": 4},
    "sensitivity": {"temperature": 1.0, "workers": 4},
}


def timed_seal(seal, complete, timing):
    """Persist the original measurement. Offline replay never re-times inference."""
    if timing is None:
        saved = json.loads(complete.read_bytes())
        timing = saved.get("timing") if isinstance(saved, dict) else None
    if not isinstance(timing, dict) or (
        type(timing.get("resumed")) is not bool
        or any(
            type(timing.get(k)) not in (float, int) or not isfinite(timing[k]) or timing[k] <= 0
            for k in ("start", "elapsed")
        )
        or any(type(timing.get(k)) is not int for k in ("timeouts", "failures", "attempts"))
        or not 0 <= timing["timeouts"] <= timing["failures"] <= timing["attempts"]
    ):
        raise ValueError("Invalid smoke timing data")
    signed = {**seal, "timing": timing}
    return {**signed, "measurement_sha256": digest(encode(signed))}, timing


def _samples(path, launch):
    if not path:
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            data = json.loads(line)
            if not isinstance(data, dict) or data.get("launch_sha256") != launch:
                raise ValueError("GPU log does not match this launch")
            stamp, used = data.get("unix_seconds"), data.get("memory_mib")
            if (
                type(stamp) not in (float, int)
                or not isfinite(stamp)
                or (rows and stamp <= rows[-1][0])
                or type(used) is not int
                or used < 0
            ):
                raise ValueError("Invalid GPU log sample")
            rows.append((stamp, used))
    if not rows:
        raise ValueError("Empty GPU log")
    return rows


def _peak(timing, samples):
    start = timing["start"]
    end = start + timing["elapsed"]
    window = [(t, mib) for t, mib in samples if start <= t <= end]
    times = [start, *(t for t, _ in window), end]
    if not window or any(b - a > 5 for a, b in itertools.pairwise(times)):
        return None
    return max(mib for _, mib in window)


def _measurement(arm, samples):
    timing = arm["timing"]
    d = arm["tracks"]["deployment"]
    usage = arm["usage"]
    seconds = None if timing["resumed"] else timing["elapsed"]
    if seconds and usage["calls"] != timing["attempts"] - timing["failures"]:
        raise ValueError("Attempt totals differ from the replayed calls")
    return {
        "matrix_sha256": arm["source"]["matrix_sha256"],
        "resumed": timing["resumed"],
        "wall_seconds": seconds,
        "episodes_per_hour": arm["source"]["n"] * 3600 / seconds if seconds else None,
        "completion_tokens_per_second": usage["completion_tokens"] / seconds if seconds else None,
        "total_tokens_per_second": (usage["completion_tokens"] + usage["prompt_tokens"]) / seconds
        if seconds
        else None,
        "attempts": timing["attempts"],
        "failed_attempts": timing["failures"],
        "timeout_attempts": timing["timeouts"],
        "failure_rate": timing["failures"] / timing["attempts"] if timing["attempts"] else None,
        "gpu_sampled_peak_mib": _peak(timing, samples) if seconds else None,
        "format_error_rate": arm["format"]["episode_format_error_rate"],
        "mixed_rate": d["diversity"]["mixed_success_failure"]["rate"],
        "direct_and_checked": d["diversity"]["direct_and_checked"]["rate"],
        "nonzero_advantages": d["diversity"]["nonzero_advantages"]["rate"],
        "mean_reward_std": d["diversity"]["mean_reward_std"],
        "mean_distinct_paths": d["diversity"]["mean_distinct_argument_paths"],
    }


def compare_smoke(runs, hourly_usd=None, gpu_log=None):
    reference = runs["primary4"]["design"]
    launch = reference["launch_sha256"]
    samples = _samples(gpu_log, launch)
    results = {}
    for cell, params in SMOKE_STUDY.items():
        run = runs[cell]
        if run["design"] != {**reference, **params}:
            raise ValueError("Inconsistent smoke cohort, launch, seeds or sampling settings")
        results[cell] = {name: _measurement(arm, samples) for name, arm in run["arms"].items()}
    contrasts = {}
    projections = {}
    for name, primary in results["primary4"].items():
        one = results["serial"][name]["episodes_per_hour"]
        four = primary["episodes_per_hour"]
        contrasts[name] = {
            "speedup": four / one if four and one else None,
            "temperature_1_minus_0.7": {
                k: results["sensitivity"][name][k] - primary[k]
                for k in (
                    "format_error_rate",
                    "mixed_rate",
                    "direct_and_checked",
                    "nonzero_advantages",
                    "mean_distinct_paths",
                    "mean_reward_std",
                )
            },
        }
    for cell in ("serial", "primary4"):
        rates = {arm: m["episodes_per_hour"] for arm, m in results[cell].items()}
        hours = (
            sum((450 if arm == "base" else 800) * ROLLOUTS / rate for arm, rate in rates.items())
            if all(rates.values())
            else None
        )
        projections[cell] = {
            "hours": hours,
            "usd": hours * hourly_usd if hours and hourly_usd else None,
        }
    return {
        "status": "diagnostic_only",
        "proof_sha256": runs["primary4"]["arms"]["base"]["source"]["proof_sha256"],
        "gpu_log_sha256": digest(encode(samples)) if samples else None,
        "launch_sha256": launch,
        "selection_sha256": reference["selection_sha256"],
        "seed_schedule_sha256": reference["seed_schedule_sha256"],
        "settings": SMOKE_STUDY,
        "cells": results,
        "contrasts": contrasts,
        "hourly_usd": hourly_usd,
        "matched_projection": projections,
    }


def study_markdown(result):
    def number(v):
        return "—" if v is None else f"{v:.2f}"

    lines = [
        "# Week 3D.2.5 · Smoke study",
        "",
        (
            "Each row covers the same 22 tasks × 8 rollouts. Rates include client and replay overhead. "
            "Deployment diversity uses only 10 smoke tasks. Resumed cells omit speed and memory. "
            "Attempt counters on resumed cells cover the final session only."
        ),
        "",
        "| Cell | Arm | Episodes/h | Output tokens/s | Total tokens/s | Failed / attempts | Timeouts | Sampled device peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, arms in result["cells"].items():
        for name, m in arms.items():
            lines.append(
                f"| {cell} | {name} | {number(m['episodes_per_hour'])} | "
                f"{number(m['completion_tokens_per_second'])} | {number(m['total_tokens_per_second'])} | "
                f"{m['failed_attempts']}/{m['attempts']} | {m['timeout_attempts']} | {m['gpu_sampled_peak_mib'] or '—'} |"
            )
    lines.extend(
        [
            "",
            "## Paired comparisons",
            "",
            (
                "Speedup compares four workers with one at temperature 0.7. Differences in percentage points "
                "compare 1.0 minus 0.7 at four workers. Format errors cover all tracks."
            ),
            "",
            "| Arm | Speedup | Δ mixed | Δ direct and checked | Δ nonzero | Δ format errors |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, comp in result["contrasts"].items():
        gaps = comp["temperature_1_minus_0.7"]
        cells = [
            f"{100 * gaps[k]:+.1f}"
            for k in ("mixed_rate", "direct_and_checked", "nonzero_advantages", "format_error_rate")
        ]
        lines.append(f"| {name} | {number(comp['speedup'])} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Rough projection for 16,400 rollouts",
            "",
            (
                "Uses each model's smoke rate for 450 Base and 800 tasks per adapter. Excludes setup and downtime. "
                "A dash indicates no usable measurement or no price supplied."
            ),
            "",
        ]
    )
    for cell, estimate in result["matched_projection"].items():
        lines.append(
            f"- {cell} · hours {number(estimate['hours'])} · USD {number(estimate['usd'])}"
        )
    return "\n".join(lines) + "\n"
