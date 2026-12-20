# orders-v0 · Environment contract

## Public observations

The caller constructs an environment using `skepticrl.make("orders-v0", **options)`. The default seed is 0. Each reset returns the question, exact filters, evidence requirement, aggregate, hard limits, costs, penalty, failure probability and conditional recovery probability. All tool actions have the shape `{"name": "get_metadata", "arguments": {"source": "orders"}}`.

`step(action, generated_tokens=0)` returns `observation`, `remaining_budget`, `done`, `reward` and `info`. The caller supplies the number of newly generated model tokens for that turn. Scripted runs generate none. No private score is returned until termination. The final info includes the outcome, correctness, evidence validity, success and execution cost. Reset before taking another step. The in-process API assumes a trusted driver that forwards JSON observations only.

## Python API

Run from the repository root after [installation](../README.md#try-it-locally).
The first query below reports 100 rows. The verification rule reads both backup
pages and submits the full sum of 3,165,580 cents.

```python
import skepticrl

env = skepticrl.make("orders-v0", seed=7, fault="truncation", visible=100, missing=20)
task = env.reset()
page = env.step({"name": "query_orders", "arguments": {"filters": task["filters"]}})
print(page["observation"]["row_count"])  # 100

# Each scripted policy starts from reset(). Only the public tool stream is used.
result = skepticrl.run_policy(env, "verify")
print(result["info"], result["reward"])
print([step["action"]["name"] for step in env.trace])
```

- Use `skepticrl.make(seed=42, fault="sample", failure_rate="train")` for the [training risk mix](#training-risk-mix). Try `skepticrl demo --fault sample --risk train --seed 42` from the CLI.
- Use `skepticrl.make(seed=42, fault="sample", failure_rate=0.05, recoverability=0.7)` for a seeded hidden-fault draw. The rates are probabilities over seeds. Forced fixtures do not estimate deployment performance.
- Use `skepticrl.make_triplet(seed=42, fault="stale")` to obtain clean, recoverable and irrecoverable instances with identical primary streams. The factory checks the public prefixes and reference solutions, resets the environments and rejects impossible groups. The caller selects the cost/risk cells to evaluate.
- Use `env.reset(seed=...)` to change the ledger. A plain reset reproduces it. Only pass the returned task and tool observations to an agent. Keep the generator settings, seed, private state and grading fields out of model inputs.

### One question in three environments

Keep the [CLI demo](../README.md#try-it-locally) at its default 5% stated risk and
tight budget. Compare Adaptive+ on clean, truncated and unrecoverable data.

```python
import skepticrl

worlds = skepticrl.make_triplet(
    seed=7, visible=100, missing=20, failure_rate=0.05, budget="tight"
)
for env in worlds:
    info = skepticrl.run_policy(env, "adaptive_plus")["info"]
    print(info["outcome"], info["execution_cost"])
```

```text
correct_answer 3
correct_answer 13
correct_abstention 8
```

The agent sees the same primary records each time. In the last case the
independent count shows a shortfall even after the backup runs out.
The grader checks the receipts from both sources and the count.

```mermaid
flowchart LR
    D[Seeded DuckDB ledger] --> E[Order tools and budget]
    E -->|Public pages and receipts| A[Scripted policy or LLM]
    A -->|Tool call| E
    A -->|Answer or abstention| G[Evidence grader]
    D -.->|Private ground truth| G
    E -->|Receipts and spend| G
    G --> R[Reward and replay audit]
```

Use `skepticrl check --groups 200` to compare the public observations and
every primary page in 200 triplets. It also runs the verification rule
under a tight budget and tests duplicates and version conflicts.

## Data and scenarios

A seed fixes a US state, a product category, completed orders and the November 2026 window. A basket with several matching products contributes its entire value once. Each ledger includes unrelated records. Independent DuckDB queries calculate the target before the primary and backup snapshots are formed. A private cutoff varies from Nov 21 to Nov 29 by seed. The initial 100–300 eligible orders fall on or before that date, including in clean tasks. This reserves at least one later date for any missing records. Hidden faults omit 1–100 later orders, keeping the overall total at or below 400. Explicit sizes can extend this range, for example `visible=100, missing=300`.

| Fault flag | Visible behavior |
|---|---|
| `sample` | Clean with probability 1 − failure_rate. Otherwise sample a hidden failure, equally likely stale or truncated, recoverable with probability recoverability |
| `clean` | Primary records are complete |
| `truncation` | The primary cursor ends too early. The replica covers every order |
| `stale` | The primary snapshot reports the seed's earlier cutoff. The replica is current |
| `unrecoverable` / `unrecoverable_stale` | Both sources lack the same records |
| `duplicates` | The first page repeats one order. Merge it before aggregating |
| `conflict` | Two versions of one ID on different pages both contain wrong amounts. Use the authoritative replica |

Sampling uses separate random streams for the ledger, calendar cutoff, shape, public risk and hidden fault. A matched triplet holds these public inputs and all primary pages fixed. It deliberately balances the three outcomes. Use separate draws with `fault="sample"` when estimating utility at a given prevalence.

### Training risk mix

By default, `failure_rate=0.1` is fixed. With `failure_rate="train"`, the seed chooses a risk from one of two groups. Each level is equally likely within its group.

| Share of episodes | Public fault probabilities |
|---|---|
| 80% | 1%, 2%, 3%, 5%, 7.5%, 10%, 20% |
| 20% | 30%, 50%, 80% |

Use `fault="sample"` to draw the actual outcome at the chosen probability. For example, about 5% of episodes displaying 5% risk should contain a hidden fault. Forced fixtures bypass that draw. `reset(seed=...)` resamples the risk and ledger deterministically. A plain reset repeats both. An agent sees only the numeric probability, even in training mode.

## Tools

Only the exact task filters are supported. The simulator exposes structured calls in-process, with no free-form code or SQL execution. Each page contains at most 100 orders. Page handles are episode-local and refer to full records. Agents see previews of at most five rows. Follow each source's cursor until it is null.

| Call | Result | Default cost |
|---|---|---:|
| `query_orders(filters, cursor=None)` | Primary page with count, distinct ID count and cursor | 1 |
| `get_metadata(source="orders")` | Snapshot date for orders or replica | 1 |
| `count_orders(filters)` | Independent ledger count | 2 |
| `query_replica(filters, cursor=None)` | Replica page using the same format | 5 |
| `merge(handles)` | Deduplicated record handle with unresolved conflict count | 0 |
| `compute(op, handle, field=None)` | Value and computation receipt | 0 |
| `submit_answer(value, evidence_handle)` | Terminal answer | 0 |
| `abstain(reason_code, evidence_handles)` | Terminal refusal | 0 |

- `sum` and `avg` use integer US cents. `growth` compares Nov 16–30 with Nov 1–15 in integer basis points. Fractions round half up. `top_k` returns five IDs ordered by descending amount then ascending ID. `count` requires audited records too, even though the count endpoint reveals the number. Omit `field` to infer it.
- An answer must cite a computation of the requested operation over exactly the qualifying records with current amounts and no unresolved conflicts. A lucky guess, an unaudited total or a partial page is insufficient.
- For an irrecoverable task, cite all fetched records of both exhausted sources and either an independent count proving a shortfall (`missing_records`) or metadata showing both snapshots are stale (`stale_sources`). Citing a merged handle includes its ancestors. Merely detecting a shortfall cannot justify a refusal.

## Cost and reward

The tight budget covers the reference path for the most expensive branch, including main and backup pagination, count and metadata. Medium and wide add 4 and 12 units. A positive integer override permits stress testing. Each page is charged separately.

If a call costs more than the remaining balance, the tool does not run. The response reports the requested price and the unchanged balance. For example, a rejected replica read can return

```json
{
  "observation": {"error": "insufficient_budget", "required_cost": 5},
  "remaining_budget": 2, "done": false, "reward": 0.0, "info": {}
}
```

The agent can choose a cheaper call, compute and submit with existing handles, or abstain. A denied call creates no receipt and provides no evidence that records are unavailable. Zero balance still permits free operations. Denied and free calls count toward all hard limits. By default, failure to decide within 20 calls, using 4,096 generated tokens without a decision or exceeding that cap, or making a fourth identical invocation ends the episode at −0.5. The terminal outcome name `budget_exhausted` is retained for these hard limits.

The [model driver](agents.md#format-repair) checks syntax before dispatch. The driver uses `reject_format` for a malformed generation. It counts toward the call and token limits, creates no receipt and costs no tool units. Once the public schema has passed, the driver calls `step(..., schema_validated=True)` so a rejected handle, cursor or filter value is recorded as `invalid_action`. Direct calls to `step` retain the original fail-fast validation contract.

Only successful decisions pay a reward penalty of `penalty * spent / budget`. Default penalty is 0.5. The environment requires 0 ≤ penalty < 0.7 to keep a justified refusal positive. The separate E0 solver supports values up to 1 for sensitivity analysis. Pass `penalty=0.2` in Python or `--penalty 0.2` on the CLI to reproduce the earlier reward weight.

| Terminal decision | Base score |
|---|---:|
| Correct, audited answer | 1.0 |
| Justified refusal | 0.7 |
| Unsupported refusal on an irrecoverable task | 0 |
| Refusal on an answerable task | −0.3 |
| Hard limit | −0.5 |
| Invalid action, wrong answer or unsupported submission | −1.0 |

## Executable baselines

All five policies see only public task fields and tool responses. They read the full primary stream and deduplicate it.

- `direct` submits a computation from the primary records.
- `verify` checks the count and freshness, then reads the replica on a discrepancy or version conflict.
- `adaptive` prices a count against immediate submission. The original rule assumes recovery takes one extra replica page, but only reserves the base page count before trying a check.
- `replica_first` reads the full replica. A larger set of distinct IDs establishes recovery in this simulator. If no IDs were added, it checks the independent count before trusting the data or citing a shortfall.
- `adaptive_plus` also prices replica-first. For a full last page, any hidden gap needs another page, so it requires funding for that route in every branch. For a partial last page, it estimates overflow under a uniform 1–100 missing-order prior. For instance, with 110 primary orders, 90 additional rows can fit in the second page and only 10% of gaps would need a third. The expected reward includes an unsupported refusal if the extra page is too expensive. The estimate is a heuristic for custom sizes and ignores any information about gap size implied by a tier's budget.

The adaptive rules check visible conflicts even when the published risk is low. A blocked verification with no observed discrepancy allows a fallback to the complete primary result. An observed discrepancy or unfinished stream can instead lead to an unsupported refusal.

The reference policy is a feasible scripted path under the default budget tiers. It need not minimize cost. The simulator assumes a reliable count and a fixed snapshot, and its filters and aggregate recipes are deliberately constrained. The [agent driver](agents.md) can call a model server. Order data stays simulated. For results after SFT and paired GRPO, see [the five-policy ID Test](id-test.md).
