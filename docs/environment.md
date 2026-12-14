# orders-v0 · Environment contract

## Public observations

The caller constructs an environment using `skepticrl.make("orders-v0", **options)`. The default seed is 0. Each reset returns the question, exact filters, evidence requirement, aggregate, hard limits, costs, penalty, failure probability and conditional recovery probability. All tool actions have the shape `{"name": "get_metadata", "arguments": {"source": "orders"}}`.

`step(action, generated_tokens=0)` returns `observation`, `remaining_budget`, `done`, `reward` and `info`. The caller supplies the number of newly generated model tokens for that turn. Scripted runs generate none. No private score is returned until termination. The final info includes the outcome, correctness, evidence validity, success and execution cost. Reset before taking another step. The in-process API assumes a trusted driver that forwards JSON observations only.

## Data and scenarios

A seed fixes a US state, a product category, completed orders and the November 2026 window. A basket with several matching products contributes its entire value once. Each ledger includes unrelated records. Independent DuckDB queries calculate the target before the primary and backup snapshots are formed. The first 100–300 eligible orders normally fall on Nov 1–24. Hidden faults omit 1–100 later orders, keeping the overall total at or below 400. Explicit sizes can extend this range, for example `visible=100, missing=300`.

| Fault flag | Visible behavior |
|---|---|
| `sample` | Clean with probability 1 − failure_rate. Otherwise sample a hidden failure, equally likely stale or truncated, recoverable with probability recoverability |
| `clean` | Primary records are complete |
| `truncation` | The primary cursor ends too early. The replica covers every order |
| `stale` | The primary snapshot ends on Nov 24. The replica is current |
| `unrecoverable` / `unrecoverable_stale` | Both sources lack the same records |
| `duplicates` | The first page repeats one order. Merge it before aggregating |
| `conflict` | Two versions of one ID on different pages both contain wrong amounts. Use the authoritative replica |

Sampling uses separate random streams for data, shape and faults. A matched triplet holds these public inputs and all primary pages fixed. It deliberately balances the three outcomes. Use separate draws with `fault="sample"` when estimating utility at a given prevalence.

## Tools

Only the exact task filters are supported. The simulator exposes structured calls in-process, with no free-form code or SQL execution. Page handles are episode-local and refer to full records. Agents see previews of at most five rows. Follow each source's cursor until it is null.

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

The tight budget covers the reference path for the most expensive branch, including main and backup pagination, count and metadata. Medium and wide add 4 and 12 units. A positive integer override permits stress testing. Charge every page independently. Stop before exceeding the budget, after 20 calls, above 4,096 caller-reported tokens, or on a fourth identical tool invocation. Limits are configurable. Zero-cost actions still consume a turn.

Only successful decisions pay a reward penalty of `penalty * spent / budget`. Default penalty is 0.2. The full environment uses a penalty below 0.7 to keep a justified refusal positive. The analytical E0 sweep can use larger values for sensitivity analysis.

| Terminal decision | Base score |
|---|---:|
| Correct, audited answer | 1.0 |
| Justified refusal | 0.7 |
| Unsupported refusal on an irrecoverable task | 0 |
| Refusal on an answerable task | −0.3 |
| Hard limit | −0.5 |
| Invalid action, wrong answer or unsupported submission | −1.0 |

The reference policy is a feasible scripted path. It need not minimize cost. The simulator assumes a reliable count and a fixed snapshot, and its filters and aggregate recipes are deliberately constrained. It does not implement live APIs, LLM rollouts or the later SFT/GRPO training stages.
