# Week 3B.4 · Frozen SFT comparison and E5 protocol

**The main SFT comparison uses update 238 in both arms.** Each arm sees the same 1,900 training dialogues twice. Only discretionary target weights change. Validation ranks separate candidate checkpoints for follow-up work. No student has been trained or evaluated in this step.

[Public protocol and counts](data/sft-protocol.json) · [Partition](../src/skepticrl/training/partition.py) · [Batching and validation](../src/skepticrl/training/alignment.py) · [Freeze command](../src/skepticrl/training/freeze.py)

## Reproduce on CPU

Start from the [replayed corpus](sft-corpus.md) and [token export](sft-tokens.md) in the repository root. The freeze needs neither a tokenizer installation nor model weights once those files exist.

```bash
skepticrl sft-freeze
skepticrl sft-freeze --check
cmp docs/data/sft-protocol.json artifacts/training/v1/sft-protocol/report.json
```

The command verifies both pinned manifests and their files, reconstructs the split and schedule, derives E5 IDs from the ID Test design and replays seven independent examples. Existing output is verified without replacement. `--check` fails if no freeze exists. Alternate paths use `--source`, `--tokens` and `--out`. The release pins the SHA-256 of the complete report, including the digests of the private artifacts. Changing a rule requires a new protocol version before comparing model runs.

The private directory `artifacts/training/v1/sft-protocol/` stores `split.json` with row indices, byte offsets and checksums, `updates.jsonl` with one optimizer group per line, `e5-ids.json` with ordered IDs, `report.json` and `manifest.json`. Only the aggregate report is copied to Git. Keep all IDs, row metadata and loss weights out of the rendered prompt.

## Hold out whole dialogues

Reserve 5% of each source stream. Within a stream, allocate whole dialogues to task families by largest remainder, breaking equal remainders alphabetically. Rank eligible dialogues within each cell by ascending SHA-256 of UTF-8 `42:<task_id>`. Holdout selection never uses model behavior or losses.

| Source | Train | Validation |
|---|---:|---:|
| Standard, calibrated | 950 | 50 |
| Standard, balanced | 380 | 20 |
| Verify | 285 | 15 |
| Freshness | 285 | 15 |
| **Total** | **1,900** | **100** |

Twenty-two groups share the same initial token prefix across distinct ledgers. All members of repeated groups stay in training. Validation therefore represents unique openings. The checker rejects overlap in task IDs, seeds, snapshots, token rows or initial inputs. All later turns stay with their conversation. The validation set includes 60 clean, 23 recoverable and 17 unavailable tasks. Its 14 missing-record proofs, three dual-timestamp proofs and four conflict recoveries are useful for checking coverage. Estimate behavioral performance separately on [Dev](training.md#evaluation-protocol).

## Matched updates

Use the pinned Qwen3-4B revision with thinking off, 5,120 positions and dynamic padding. Copy the same initial LoRA weights into both runs. Fix optimizer, schedule, seed 42 and numerical settings across arms. Record the final training configuration before the first update. Keep Weighted (0.2) in reserve and label any later run separately.

Shuffle indices by SHA-256 of UTF-8 `42:<epoch>:<index>`, starting epochs at 1 and dialogue indices at 0. Each epoch has 118 groups of 16 dialogues and one final group of 12. Use **one optimizer and scheduler step per group**. Microbatches may split the work to fit memory. Sum the weighted negative log-likelihood over the whole group and divide by the sum of target weights for that group. Shift targets and their weights together exactly once. Averaging microbatch means would give short microbatches excessive influence.

| Per training epoch | Full | Selective |
|---|---:|---:|
| Optimizer updates | 119 | 119 |
| Positive-weight calls | 12,677 | 11,301 |
| Supervised tokens | 665,830 | 589,370 |
| Unpadded input and target tokens processed | 36,634,364 | 32,758,077 |

Keep previously masked actions visible in later prompts. Skip standalone zero-loss calls only after assigning dialogue groups. Never repeat examples to fill the Selective budget. The two runs match dialogue exposure and updates. Report the remaining compute difference using actual processed and padded tokens, optimizer steps, GPU time and peak memory.

```python
from functools import partial
from skepticrl.training.alignment import update_examples
from skepticrl.training.freeze import TOKENS, load_protocol
from skepticrl.training.partition import read_turns

split, groups, protocol = load_protocol()
read = partial(read_turns, TOKENS / "tokens.jsonl", split)
batch = groups[0]
examples = update_examples(batch["indices"], read, "selective")
assert next(examples)["labels"][-1] == 151645
```

## Validation and checkpoint policy

At updates **119 and 238**, disable dropout and score every unfiltered validation turn under teacher forcing, even for Selective. Use `ValidationLosses(split["validation"])`. Pass `add_dialogue(index, read(index), token_nll_by_turn)` a list of token NLLs per turn aligned to the target through EOS. Exclude headers, previous calls, tool observations and padding. Compute unweighted means over tokens, with these fixed denominators.

| Metric | Target set | Tokens | Purpose |
|---|---|---:|---|
| `val_loss_all` | Every held-out action | 32,587 | Overall fit |
| `val_loss_required` | Selective weight 1 | 28,972 | Candidate selection |
| `val_loss_optional` | Selective weight 0 | 3,615 | Diagnostic only |

Save `{"epoch": epoch, **meter.result()}` for both epochs. Call `select_checkpoint(records, expected_targets=protocol["alignment"]["val_targets_sha256"])` separately for each arm. Select the lower unrounded required loss. An exact tie goes to the earlier epoch. Reject incomplete coverage, nonfinite values or a different target fingerprint. Preserve both checkpoints and report both losses. The main matched-step comparison and the two SFT entries in E5 always use the final checkpoint. Report validation-selected candidates separately, including their step numbers. Reserve Dev for the [3D behavioral checks](training.md#3d--check-readiness-for-grpo). Prohibit Test, OOD and E5 results from influencing any training or selection decision.

## E5 · Generalization to changed tool interfaces

[Interface transformations](../src/skepticrl/agents/perturb.py) · [Paired design and scoring](../src/skepticrl/agents/e5.py) · [CPU checks](../src/skepticrl/agents/e5_check.py)

E5 asks how much performance survives a consistent change to the interface of the same retail simulator. E5 letters are local to this experiment. Every condition starts from the frozen Standard AB prompt, pagination guidance and clarified tools. Hold the ledger, question, risk, budget, costs, grading rules, sampling seed and decoding settings fixed.

| Condition | What changes |
|---|---|
| Baseline | Original Standard AB interface |
| A | All eight function names, including references in examples, history and the cost table |
| B | Semantically equivalent function descriptions only |
| C | Argument keys including nested filters, plus corresponding references in the task, schema, history and receipt keys for handle and value |
| D | A, B and C together |

The [versioned adapter](../src/skepticrl/agents/perturb.py) specifies every mapping and rewritten description. The public report pins their digest and the five rendered interface fingerprints. For example, D exposes `fetch_transactions(criteria=..., page_token=...)`. The adapter preserves cursor values, IDs, preview data and enum values. It maps returned actions back to canonical tools. A stale spelling or malformed call enters the usual format retry flow, consuming tokens. A shorter description or a renamed field may change token counts. Include format and token diagnostics alongside the decision metrics.

**Selection is fixed before inference.** Take 220 distinct tasks from the pinned ID Test design in original manifest order. Rank units by SHA-256 of UTF-8 `42:<unit_id>` within each stratum. Take ten sampled tasks at each of ten published risk levels without inspecting realized failures, ten examples of each observable type, and 15 whole triplets of each hidden-fault family. This gives 100 deployment cases, 30 observable cases and 90 triplet members. The E5 subset overlaps ID Test by design. It is a paired diagnostic, separate from the main 1,000-case utility estimate and the price/wording OOD split.

Run all five conditions in isolated contexts on the same 220 IDs per checkpoint (1,100 episodes). Use the base model, both final SFT checkpoints and the final GRPO checkpoint. Freeze checkpoint identities first. A caller supplies the corresponding frozen vLLM backend to `evaluate_e5(root, backend, protocol["e5"])`. Keep per-model records private. `compare_e5` requires the complete matrix and scores each condition against baseline.

- **Primary contrast** is D minus baseline mean terminal reward over the 100 deployment tasks, including failures. Negative values indicate a loss under the combined shift.
- **Secondary contrasts** include A/B/C against baseline, full-triplet success on 30 groups, observable recovery, evidence-valid refusal recall, overall success, mean cost, format error rate and conditional decision success. Report denominators. Interpret individual perturbations descriptively.
- **Uncertainty** uses 1,000 paired bootstrap draws with seed 42 and percentile 95% intervals for utility, triplet success, overall success and mean cost. Resample within tracks, preserving triplets and sharing draws across conditions.

The CPU replay covered seven synthetic scenarios, eight tools, five operations and both refusal proofs. Each interface executed 60 scripted calls with identical canonical traces. This tests the adapter and environment. It provides no model performance estimates or evidence of transfer to other domains.
