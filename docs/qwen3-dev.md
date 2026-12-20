# Qwen3-4B · Dev results

The selected configuration combines pagination examples with clarified tool descriptions and a repair hint for `top_k`. It performs well when the source is healthy. It still misses silent failures. The [final comparison](id-test.md) uses this prompt for all four model policies.

[Frozen configuration](../configs/qwen3-4b-ab.json) · [Aggregate data](data/qwen3-dev.json) · [Reproduction guide](agent-study.md)

## Smoke · 22 diagnostic tasks

Each of six configurations ran with three prompts on the same tasks. The 396 episodes describe 22 distinct tasks. The last column counts episodes with at least one malformed response, including truncations and successful repairs.

| Configuration | Standard | Verify | Double pass | Format errors |
|---|---:|---:|---:|---:|
| Original | 2/22 | 2/22 | 2/22 | 6/66 |
| A · Pagination examples | 12/22 | 10/22 | 11/22 | 12/66 |
| B · Clarified tools | 12/22 | 10/22 | 12/22 | 0/66 |
| AB · Both | 14/22 | 14/22 | 14/22 | 0/66 |
| C · Expanded guidance | 7/22 | 9/22 | 9/22 | 11/66 |
| D · Thinking on | 0/22 | 0/22 | 0/22 | 65/66 |

Under Standard, the original instructions led to zero complete page reads in 18 episodes exposing a cursor. AB finished every opened paginated source in all 18 eligible episodes. The three AB strategies solved the same 14 tasks. Verify raised average simulated cost from 4.05 to 5.32. Double pass repeated all 22 drafts and corrected none of the eight wrong ones. We kept Standard for the larger comparison. The thinking run hit the 512-token turn limit in 65 episodes. Its score only describes that budget.

![Six Smoke configurations by prompt. Original scored 2/22 with each strategy. AB scored 14/22 with each.](images/qwen3_smoke.png)

## Pilot · 100 separate tasks

Each configuration ran once on 100 tasks with Standard. The cohort contains 10 hidden-fault triplets, 20 observable-track tasks and 50 risk-sampled tasks. The 300 episodes reuse the same 100 tasks across configurations. Pilot is a subset of Dev, with seeds disjoint from Smoke.

| Metric | A | B | AB |
|---|---:|---:|---:|
| Mean reward on the 50 sampled tasks | 0.486 | 0.341 | 0.601 |
| Triplets with three correct decisions | 0/10 | 0/10 | 0/10 |
| Success across all tracks | 64/100 | 58/100 | 67/100 |
| Mean simulated cost across all tracks | 3.75 | 10.02 | 4.08 |
| Observable fault recovery | 7/14 | 7/14 | 7/14 |
| Justified abstention on unavailable data | 0/11 | 0/11 | 0/11 |
| Completed all paginated sources when a cursor appeared | 66/78 | 59/78 | 72/80 |
| Episodes with invalid cursors | 1/100 | 6/100 | 7/100 |
| Episodes with format errors | 12/100 | 0/100 | 0/100 |
| Success among episodes with zero format errors | 56/88 | 58/100 | 67/100 |

**Why select AB?** It achieved the highest sampled reward, with zero format errors and a mean cost close to A. It spent 59% less per task than B. A remains an important control. On the 10 recoverable hidden-fault members of Pilot triplets, A solved five and AB solved three. A zero triplet score for all three configurations leaves that metric unresolved.

| Paired contrast | Gained / lost | Reward difference | Success difference | Cost difference |
|---|---:|---:|---:|---:|
| AB − A | 6 / 3 | +0.115 [−0.003, 0.271] | +3 pp [−2, 9] | +0.33 [−0.25, 1.01] |
| AB − B | 10 / 1 | +0.260 [0.114, 0.422] | +9 pp [3, 15] | −5.94 [−6.99, −4.91] |

Intervals use 1,000 paired bootstrap draws with seed 42. Resample tracks independently with shared draws across arms, keeping each triplet intact. Reward uses only the sampled track. Cost and success use all tracks. The AB versus A intervals include zero. With only ten triplets, a single changed group moves the rate by ten percentage points. An all-zero bootstrap distribution gives no information about unseen successes.

## What the aggregate score hides

![AB solves 41 of 42 normal tasks and none of eight faulty ones in the sampled track.](images/qwen3_pilot.png)

On the sampled track, AB improved on A by three healthy cases. All eight actual faults were missed. Among the 15 tasks at 30%, 50% or 80% declared risk, AB never tried a count, freshness check or backup read. This small cohort cannot establish a general failure rate.

| Observed failure | Trace evidence | Training target |
|---|---|---|
| Wrong source during recovery | In all seven AB cursor failures, the model passed `replica:100` to `query_orders`. In B, all six failures used a data handle as a cursor. | Continue on the source that issued the cursor. Only use handles for data operations. |
| Ignoring conflicting versions | AB resolved all seven exact duplicates but none of the seven amount conflicts. | Read the authoritative replica, recompute on that source and cite the new result. |
| Missing evidence for refusal | AB never checked primary freshness and obtained only one independent count in 100 tasks. | Collect evidence from both sources, then recover or justify abstention. Include inexpensive direct answers too. |

In one average-order task, the primary returned 100 rows. A and B both submitted $241.76. AB read the extra 20 rows from the second replica page and correctly reported $247.34. On another task of the same type, A got $252.18 from 120 rows while AB sent the replica cursor to the primary and failed.

**Potential confound.** In this Pilot, all 30 triplet members exposed exactly 100 primary rows with no next page. AB opened the replica in all 30. All other tasks exposed a next page, and AB opened the replica in just 3/70. Task type and pagination vary together. The [pagination experiment](dev-extension.md#pagination-control) changes primary page boundaries on these same triplets.

## Comparison on the same 100 tasks

Against the direct rule, AB gained three successes on repairable triplet members, tied on every observable case and lost one clean risk-sampled task. All three gains involved retrieving the second replica page. AB paid 4.08 simulated tool units per task compared with 2.07 for direct. The paired success difference of +2 percentage points has a 95% interval of [−1, +5].

On the 50 risk-sampled tasks, `adaptive_plus` solved all eight actual faults. AB solved none. AB's mean reward was lower by 0.252 with a paired 95% interval for AB minus `adaptive_plus` of [−0.420, −0.085]. These results describe the selected Pilot. The remaining 800 Dev tasks provide a separate comparison under the frozen prompt.

## Reproduction and scope

The public snapshot contains aggregate metrics and source fingerprints. Raw messages, episode logs and endpoints stay local. Regenerate the Smoke and Pilot figures from the repository root with the plotting extra installed.

```bash
python scripts/plot_qwen.py
```

The [reproduction guide](agent-study.md) covers inference and offline replay. The [matched report](matched-pilot.md) selects identical Pilot IDs from the full Dev script runs. The [training plan](training.md) uses new seeds. Prompt selection used Dev only.
