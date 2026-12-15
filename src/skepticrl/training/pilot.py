"""Build and verify the 120-example SFT skill pilot on private Train cases only."""

import json
from collections import Counter
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

from ..agents.protocol import ENABLE_THINKING, PROTOCOL
from ..agents.schemas import tools_for
from ..benchmark import store
from ..scenario import RISK_GRID
from .coverage import BANDS, register_prefixes, summarize
from .sampling import plan_cases
from .screening import screen

SIZE = 120
DEFAULT_OUT = Path("artifacts/training/v1/skill-pilot")
LESSONS = ("standard", "verify", "standard", "freshness")


def lesson_for(index: int, risk: float) -> str:
    """Every 30-task block covers the risk grid once, with three cases per level."""
    return LESSONS[(index // 30 + RISK_GRID.index(risk)) % len(LESSONS)]


def _cases():
    # Compute in small batches so a pilot never has to materialize the full 2k plan.
    for start in range(0, 1200, SIZE):
        plan = plan_cases("sft", SIZE, offset=start)
        store.check_isolation({"sft": plan})
        for line in store._audit(plan).splitlines():
            yield json.loads(line)


def _line(value) -> bytes:
    # Preserve the prompt, schema and tool argument field ordering used at inference.
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def _slots(initial):
    """Preserve the original fault × risk mix. Reserve diverse timestamp proofs."""
    quota = Counter((r["fault"], r["risk_band"]) for r, _ in initial)
    for band in BANDS:
        # Stale pairs also admit a count proof. Retain both techniques without
        # letting the common count proof consume every available demonstration.
        key = ("unrecoverable_stale", band)
        if quota[key] < 3:
            raise ValueError("Insufficient stale pairs for the three page shapes")
        for pages in (1, 2, 3):
            quota[key] -= 1
            quota[(*key, pages)] = 1
    return quota


def _collect():
    """Fill empty slots with new Train indices. No second attempt on the same task."""
    examples, rows, prefixes = [], [], {}
    plan = bytearray()

    def candidates():
        for i, record in enumerate(_cases()):
            plan.extend(store.encode(record) + b"\n")
            yield screen(i, record, lesson_for(i, record["options"]["failure_rate"]))

    stream = candidates()
    initial = list(islice(stream, SIZE))
    quota = _slots(initial)
    for row, demo in chain(initial, stream):
        bucket = (row["fault"], row["risk_band"])
        if "stale_sources" in row["skills"]:
            bucket += (row["primary_pages"],)
        row["selected"] = row["admissible"] and quota[bucket] > 0
        if row["selected"]:
            if any("error" in s["observation"] for s in demo.trace):
                raise ValueError("Selected demonstration contains a failed call")
            register_prefixes(prefixes, demo)
            line = _line(demo.example())
            row.update(example_index=len(examples), example_sha256=store.digest(line))
            quota[bucket] -= 1
            examples.append(line)
        rows.append(row)
        if len(examples) == SIZE:
            break
    if len(examples) != SIZE:
        raise ValueError("Insufficient eligible SFT cases in the pilot reserve")
    if any(quota.values()) or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete quota or duplicate task")
    report = summarize(rows, SIZE, len(prefixes))
    if any(v["status"] != "covered" for v in report["skills"].values()):
        raise ValueError("Missing required skill in pilot")
    routes = report["decisions"]["standard_clear"]["full"]
    if not 0 < routes["checks"] < routes["n"]:
        raise ValueError("Autonomous examples collapsed to a single route")
    report["protocol"] = {
        "schema": "skill-pilot-v1",
        "mode": "sft",
        "protocol": PROTOCOL,
        "guidance": "pagination",
        "tool_version": "clarified",
        "enable_thinking": ENABLE_THINKING,
        "loss_unit": "message",
        "generated_tokens_per_call": 0,
        "n": len(examples),
        "next_offset": len(rows),
        "plan_sha256": store.digest(bytes(plan)),
    }
    return {
        "sft.jsonl": b"".join(examples),
        "candidates.jsonl": b"".join(_line(r) for r in rows),
        "tools.json": _line(tools_for("clarified")),
        "report.json": (json.dumps(report, indent=2, allow_nan=False) + "\n").encode(),
    }, report["protocol"].copy()


def build_pilot(out: Path, *, check: bool = False) -> dict:
    """Replay from deterministic Train indices and byte-compare even on a normal rerun."""
    if check and not out.is_dir():
        raise ValueError("No existing pilot to check")
    files, manifest = _collect()
    manifest["files"] = {name: store.digest(data) for name, data in files.items()}
    files["manifest.json"] = store.encode(manifest) + b"\n"
    if check or out.exists():
        for name, contents in files.items():
            path = out / name
            if not path.is_file() or path.read_bytes() != contents:
                raise ValueError(f"Pilot mismatch in {name}. Original files left untouched.")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "pilot"
            stage.mkdir(mode=0o700)
            for name, data in files.items():
                (stage / name).write_bytes(data)
            stage.rename(out)
    return manifest


def add_pilot_command(commands):
    p = commands.add_parser("sft-pilot", help="Build 120 verified Train demonstrations offline")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Private output directory")
    p.add_argument("--check", action="store_true", help="Regenerate and check an existing pilot")


def pilot_command(args):
    manifest = build_pilot(args.out, check=args.check)
    print(f"Verified {manifest['n']} examples from {manifest['next_offset']} Train candidates")
    print(f"Audit report: {args.out / 'report.json'}")
