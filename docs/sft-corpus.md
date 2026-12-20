# Mixed SFT corpus · Week 3B.2

**2,000 private Train dialogues passed independent replay from disk.** The validator executed 13,311 serialized assistant calls, including the final submission or refusal in each dialogue. The [aggregate audit](data/sft-corpus.json) matches the [Week 3B.1 rehearsal](data/sft-mix.json) for every selection metric. These are scripted demonstrations. The [training audit](sft-audit.md) separates the 1,900 training dialogues from the 100 held out for validation. The [Dev comparison](sft-compact.md) reports behavior after training.

## Reproduce locally

From the repository root after [installation](../README.md#try-it-locally), run on CPU. No server or model weights are needed.

```bash
skepticrl sft-export
skepticrl sft-export --check
cmp docs/data/sft-corpus.json artifacts/training/v1/sft-mix-2000/report.json
```

The initial export builds a private directory beside the destination. It moves the directory into place only after all checks pass. A normal rerun and `--check` both verify the existing files without replacing them. The explicit check also fails if the directory is missing. Use `--out PATH` for a separate private destination.

| File in `artifacts/training/v1/sft-mix-2000/` | Use |
|---|---|
| `sft.jsonl` | One training dialogue per line. Only `messages` and message-aligned `loss.full`, `loss.selective`, `loss.weighted` are present. |
| `tools.json` | Shared clarified tool definitions. Supply these to the chat template. |
| `candidates.jsonl` | Private audit of all 2,108 attempts, including stream, index, snapshot, grades, costs and action roles. Only accepted rows have a zero-based `example_index` and a SHA-256 of the corresponding line including its newline. |
| `report.json` | Aggregate selection, skill and proof counts, costs, weights and digests. This is the only file copied to `docs/data/`. |
| `manifest.json` | File checksums, protocol, digest of the consumed plan and next unused index per stream. |

Render only the messages and shared tools. Keep supervision weights outside the prompt. Never append the audit record or grader feedback to a conversation.

## What passed

The [sampler](training.md#mixed-sft-sampling) admitted 1,000 calibrated Standard, 400 balanced Standard, 300 Verify and 300 Freshness examples. Of 108 rejected attempts, 96 gave wrong answers, five lacked valid evidence and seven exceeded twice the matched Verify spend. All retained examples have valid evidence and were completed without a failed tool call.

| Audited skill | Eligible dialogues | Demonstrated | Full turns | Selective turns |
|---|---:|---:|---:|---:|
| Primary pagination | 1,388 | 1,388 | 3,436 | 3,436 |
| Exact duplicate merge | 91 | 91 | 91 | 91 |
| Replica pagination | 572 | 572 | 1,476 | 1,476 |
| Complete replica read | 735 | 735 | 2,211 | 2,122 |
| Conflict recovery | 92 | 92 | 428 | 428 |
| Primary freshness check | 2,000 | 575 | 575 | 575 |
| Count-based refusal | 353 | 303 | 606 | 453 |
| Dual-timestamp refusal | 181 | 50 | 150 | 150 |
| Direct compute and submit | 1,285 | 490 | 980 | 490 |
| Start an extra check | 2,000 | 1,510 | 1,510 | 642 |

Eligibility describes opportunities on the retained paths. Skills overlap, so adding rows double-counts calls. Selective supervision keeps the final submissions of all 490 direct paths. It masks the preceding choice to compute directly and all 868 discretionary first checks. [Compare all three supervision variants](training.md#supervision-and-training).

### Which proof supported a refusal?

Of the 353 justified refusals, 172 had only a missing-record proof. The remaining 181 could use either proof. Of those, 131 cited an independent count and 50 cited both expired timestamps. Each proof also required records from both exhausted sources.

Each fraction below counts actual dual-timestamp proofs over opportunities. The nine cells measure coverage of the training data. Small cells cannot establish reliable model performance.

| Risk band | One primary page | Two | Three |
|---|---:|---:|---:|
| 1–5% | 2/10 | 5/18 | 8/18 |
| 7.5–20% | 7/22 | 7/15 | 6/26 |
| 30–80% | 8/28 | 4/26 | 3/18 |

The 2,000 selected episodes cost 19,650 simulated units. Verify spent 24,986 on the same tasks. These figures describe filtered teachers. Assess deployment utility separately on [risk-sampled evaluation tasks](training.md#evaluation-protocol).

## Audit boundary

1. The [exporter](../src/skepticrl/training/corpus.py) reconstructs each attempted case from its stream and local index. It verifies slot order, unique IDs and seed isolation, including replacements. Mixed seeds start at 3,000,000, above the original SFT, RL and benchmark ranges.
2. The [independent replay](../src/skepticrl/training/replay.py) opens the fingerprinted ledger and executes the saved arguments in order. It checks exact prompts, IDs, cursor use, responses, remaining budget, terminal grade, evidence, matched Verify cost and all three supervision arrays.
3. The [audit](../src/skepticrl/training/corpus_audit.py) groups accepted paths by stream, price, budget tier, visible anomaly, risk and page count. The full export requires coverage of all ten skills and all nine dual-timestamp cells. The rehearsal hash covers the original candidate preview plus all selection statistics. The consumed plan digest includes replacement candidates in execution order.
4. On a later check the exporter compares stored checksums, reconstructs the teacher outputs byte for byte and independently replays the saved calls again. Preserve the original dataset if a check fails. Rebuild to a new directory for comparison.

The source preserves the scripted `remaining_tokens` value of 4,096. [Week 3B.3](sft-tokens.md) recomputed it for every tool reply and verified all three token-level supervision variants in a separate export. Keep the original unchanged.
