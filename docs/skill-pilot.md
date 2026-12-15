# Week 3A · SFT skill pilot

**120 scripted Train demonstrations passed replay.** They contain 80 answers and 40 evidence-backed refusals. All ten audited skills appear. The main limitation is supervision on **when to check**. Only ten examples compute directly, and their decision to compute is masked in the selective variant. Both variants keep the final submissions. No model was trained or evaluated in this pilot.

[Aggregate report](data/sft-pilot.json) · [Generation code](../src/skepticrl/training/pilot.py) · [Replay tests](../tests/test_sft_pilot.py) · [Training plan](training.md#week-3-skill-demonstrations)

## Reproduce on CPU

Run from the repository root after [installation](../README.md#try-it-locally). The command regenerates Train cases without a model server, GPU or existing export.

```bash
skepticrl sft-pilot
skepticrl sft-pilot --check
cmp docs/data/sft-pilot.json artifacts/training/v1/skill-pilot/report.json
```

Use `--out PATH` for another private directory. The first run writes a new directory atomically. A normal rerun or `--check` reconstructs the scripted episodes, replays the actions and compares all five files byte for byte. A mismatch leaves existing files intact. The [test suite](../tests/test_sft_pilot.py) also reads the serialized arguments back from disk and independently executes every call, checking tool replies, IDs, budget, grading and masks.

## How examples were selected

The [previous audit](teacher-selection.md#what-the-first-120-tasks-miss) compared multiple rules on each task. Here, each Train index receives **one lesson before execution**. Assignment rotates over blocks of 30 indices and the published risk grid. Each risk gets six Standard, three Verify and three Freshness examples in the initial 120. Only public observations reach the rules. A failed example keeps its original outcome in the audit. The next attempt uses a fresh ledger.

| Lesson | Instruction and policy | Initial | Retained, including supplements |
|---|---|---:|---:|
| Standard | Standard AB prompt. Adaptive+ chooses how to proceed from public risk, prices, budget and observed records. | 60 | 45 |
| Verify | Explicitly request an independent count and primary freshness check. Use the existing Verify rule. | 30 | 34 |
| Freshness | Explicitly request a primary timestamp first. On expiry, read the replica and check its timestamp. A visible amount conflict takes priority. | 30 | 41 |

Every teacher follows same-source cursors and merges complete pages. On a current primary, the Freshness exercise checks the count for silent omissions. An expired primary can be replaced by a fresh complete backup. Two expired sources allow a refusal citing both metadata receipts and both complete record sets.

| Screening stage | Candidates | Correct outcome | Also valid evidence | Also within cost | Selected |
|---|---:|---:|---:|---:|---:|
| First 120 | 120 | 108 | 107 | 104 | 100 |
| Fresh indices | 544 | 493 | 485 | 484 | 20 |
| Total | **664** | **601** | **592** | **588** | **120** |

The cap is twice the same-task Verify spend, inclusive. It excludes only four otherwise successful trajectories. Another 468 admissible examples fell outside open slots. The driver keeps the first eligible example per open slot in index order. It preserves the first 120 cases' counts by fault type and broad risk band. The result has 40 clean, 40 recoverable and 40 unavailable tasks. The four recoverable faults each occur ten times.

**Coverage adjustment.** An exploratory run left a gap in timestamp-based refusals on single-page primaries. We reserved one dual-timestamp proof for every combination of three risk bands and one, two or three primary pages. This deliberately changes the curriculum. Of 20 cases with two expired sources, nine demonstrate that proof and eleven use the independently valid count proof. The other 20 unavailable cases use count proofs. One example per cell establishes coverage only. The stop at index 663 depends on these quotas.

## Skill coverage

The denominators below refer to the 120 retained trajectories. Eligibility follows the opportunity observed on that path, including whether a source was opened and returned a cursor. The count and timestamp proof opportunities overlap. A skill passes when its [receipt and action checks](../src/skepticrl/training/skills.py) pass on an admissible trajectory. Turns may support several skills.

| Skill | Eligible | Attempted | Passed | Full turns | Selective turns |
|---|---:|---:|---:|---:|---:|
| Primary pagination | 86 | 86 | 86 | 209 | 209 |
| Exact duplicate merge | 10 | 10 | 10 | 10 | 10 |
| Replica pagination | 52 | 52 | 52 | 133 | 133 |
| Complete replica read | 71 | 71 | 71 | 204 | 201 |
| Conflict recovery with clean replica | 10 | 10 | 10 | 47 | 47 |
| Primary freshness check | 120 | 71 | 71 | 71 | 71 |
| Missing-record proof | 40 | 31 | 31 | 62 | 50 |
| Dual-timestamp proof | 20 | 9 | 9 | 27 | 27 |
| Direct compute and submit | 50 | 10 | 10 | 20 | 10 |
| Check initiation | 120 | 110 | 110 | 110 | 79 |

The report's `initial_skills` includes the unscreened first batch. Its `by` section breaks down the retained sample by displayed risk, count price, budget tier, primary pages, visible anomaly and lesson. Read `n=0` as an empty group. Within a populated group, `no_opportunity` means the skill had no eligible path and `missing` means an opportunity lacked a passing example.

## What the student would see

The scripted agent replays one tool call per turn with pagination guidance, clarified tools and thinking off. Grader fields, lesson labels, seeds and hidden faults stay out of the chat. All 910 assistant calls have consistent next actions, arguments and supervision reasons at identical public histories. There are 908 distinct histories, so very few recur. This check cannot exclude conflicting lessons in similar contexts.

- **Full** supervises 910 assistant messages.
- **Selective** supervises 862. The [mask rule](../src/skepticrl/training/supervision.py) uses the public history and proposed call before seeing its result. It skips 41 discretionary first decisions (31 checks and ten direct computations) plus seven later checks. The calls and replies stay in context.
- **Both** preserve all 120 final decisions. Neither trains on prompts or tool replies. For an ordinary direct path, `query_orders → compute → submit_answer` has assistant flags `1 1 1` under full supervision and `1 0 1` under selective supervision.

### How filtering changes the decision examples

A check is the first action after reading and merging the primary when that action requests a count, timestamp or replica. Each fraction counts checks over all decisions in that band. The last column is the Pearson correlation between the numeric published risk and the binary check indicator.

| Population | 1–5% | 7.5–20% | 30–80% | r |
|---|---:|---:|---:|---:|
| Initial 120 | 31/48 | 31/36 | 35/36 | 0.299 |
| Initial 104 within cost and valid | 31/37 | 31/34 | 32/33 | 0.172 |
| Retained 120 | 42/48 | 33/36 | 35/36 | 0.147 |
| Retained Standard only | 9/15 | 13/16 | 13/14 | 0.291 |
| Standard without visible duplicates or conflicts | 8/14 | 10/12 | 9/9 | 0.370 |

The low-risk check count rises from 31 to 42 at a fixed denominator of 48. Of the 110 retained checks, 75 follow explicit instructions and four Standard examples show an amount conflict. These are the only 79 first checks that receive selective supervision. No discretionary first choice remains supervised in that variant. Correlation on a constant or empty set is undefined and reported as `null`.

The balanced Train plan, lesson schedule and proof quotas all shape these associations. They measure exposure during imitation. Evaluate learned risk sensitivity on [calibrated tasks](training.md#evaluation-protocol). Before scaling, review the scarcity of inexpensive direct paths and compare both masks on the same data. Neither mask has a measured advantage yet.

## Inspect a local example

Keep the generated directory under ignored `artifacts/`. Only the aggregate report is published.

| File | Purpose |
|---|---|
| `sft.jsonl` | One dialogue per line with structured function arguments and message-aligned `loss.full` and `loss.selective` arrays. |
| `tools.json` | Shared clarified tool definitions for chat rendering. |
| `candidates.jsonl` | Private audit of all 664 candidates, including grades, spend, proof skills, mask reasons and zero-based links to selected examples. |
| `report.json` | Coverage, selection, risk associations and protocol metadata. |
| `manifest.json` | Consumed plan digest, file SHA-256 hashes and next unused candidate index. |

This example prints the two loss flags and tool names for a dual-timestamp refusal. Change `stale_sources` to `direct_answer` or `conflict_recovery` to inspect another skill.

```python
import json
from pathlib import Path

root = Path("artifacts/training/v1/skill-pilot")
rows = map(json.loads, (root / "candidates.jsonl").read_text().splitlines())
item = next(r for r in rows if r["selected"] and "stale_sources" in r["skills"])
line = (root / "sft.jsonl").read_text().splitlines()[item["example_index"]]
example = json.loads(line)
for i, message in enumerate(example["messages"]):
    if message["role"] == "assistant":
        name = message["tool_calls"][0]["function"]["name"]
        print(example["loss"]["full"][i], example["loss"]["selective"][i], name)
```

**Before LoRA training**, render only `messages` and the shared tools with the pinned non-thinking Qwen template. The scripted backend consumes zero generation tokens, so feedback keeps `remaining_tokens` at 4,096. Recompute that field with the actual tokenizer, verify turn and context limits, and map the message flags to assistant token spans. Keep labels and audit records out of the input. Index 664 is the next unused candidate in the pilot series. The [new SFT mix](training.md#mixed-sft-sampling) uses disjoint seed ranges.
