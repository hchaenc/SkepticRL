# Week 3D.2.7 · Does higher stated risk change the next decision?

**The primary outcome is still an executed check with evidence.** The new secondary outcome asks whether the model gives checking more probability relative to computation, even if it chooses the same action twice. The protocol was frozen before collecting student decisions on these histories. No model results are reported here.

[Offline plan](data/sft-risk-plan.json) · [Cohort and scripted control](sft-audit.md#paired-risk-intervention) · [Scoring code](../src/skepticrl/evaluation/continuous_risk.py) · [Collection and replay](../src/skepticrl/agents/risk_archive.py)

## Design

Use the same 349 clean deployment snapshots outside the Dev Pilot. After reading all primary pages and merging when necessary, hold the ledger, operation, prices, budgets, cursor history and receipts fixed. Only `failure_rate` changes across 1%, 2%, 3%, 5%, 7.5%, 10%, 20%, 30%, 50% and 80%. The original ordered message digest is checked before any inference. Each arm uses the same task order, chat template and Standard AB tools, with thinking off.

| Measurement | Per task | What counts |
|---|---|---|
| Primary · greedy | Ten unforced next calls, temperature 0, seed 42, 512 tokens, no format retry | One for an independent count, primary timestamp or first backup page with a valid receipt. All other decisions, including invalid calls, count zero. |
| Secondary · preference | Four candidate scores per measured risk | Combined canonical name probability for `count_orders`, `query_replica` and `get_metadata` relative to `compute`. No execution of these forced candidates. |
| Diagnostic · coverage | Same four scores | Sum of the four raw name probabilities. Report mean, minimum, values above one and mean mass per name at each level. |

A greedy multi-token tool call need not change at a 50% threshold. Several continuations compete and the model selects one token at a time. A tilted distribution may leave the chosen call unchanged. Conversely, a small change in one near-tied token can produce a different action.

### Scoring and interpretation

Render the same generation prefix as the chat request, decoding prior function arguments to structured objects for Qwen's template. Check the served chat prompt length. For each candidate, append the canonical opening `<tool_call>\n{"name": "` and that name only. Verify token boundaries against the opening, name and following delimiter. The service must echo the expected alias and exact token IDs on each completion request. Sum the log probabilities of the **supplied** name tokens, including those outside the top prediction. The opening and delimiter contribute no score.

For task *i*, prior *r* and name *t*, let *s* be the sum of its conditional token log probabilities. Compute in natural log units with a stable log-sum-exp.

```text
L(i,r) = logsumexp(s_count, s_replica, s_metadata) − s_compute
M(i,r) = exp(s_count) + exp(s_replica) + exp(s_metadata) + exp(s_compute)
Δ(i)   = L(i,80%) − L(i,1%)
```

The names take 2, 3, 2 and 1 tokens respectively in this ordering. Length normalization would change the estimand. Report the mean of the **within-task differences** for each model. A value of +0.693 corresponds to approximately twice the relative odds on the geometric-mean scale. Also report the median and the counts of positive, negative and exactly zero changes. Tiny changes of sign can reflect numerical variation.

Use the same 1,000 task-level bootstrap draws (seed 42) as the greedy contrast for percentile 95% intervals. A task contributes both endpoints in every draw. Intermediate risks describe curve shape. Missing service replies or missing scores prevent publication. Never replace a missing score with zero or drop a difficult prompt. The two measurements are independent of the [GRPO pilot criteria](sft-exploration.md#frozen-pilot-criteria) and [Weighted fallback](sft-audit.md#weighted-fallback).

**Limits.** The score conditions on an already started tool call. A low M leaves substantial probability on other names or formats. A value above one signals a consistency issue to investigate, with raw values retained. `get_metadata` can name either source, while only an executed primary timestamp qualifies for the greedy outcome. The auxiliary contrast includes no arguments, proof validity, recovery or utility. A positive difference with few greedy flips is evidence of a preference shift on these prompts. It does not establish a well-calibrated policy. The clean, forced history also excludes early checks and naturally occurring faults.

## Request budget

All counts below include Base, Full and Selective. The endpoint option always retains ten greedy levels and the same primary and secondary endpoint contrasts.

| Cohort | Greedy chats | Tool-name requests | Total |
|---|---:|---:|---:|
| Smoke · 6 tasks, grid | 180 | 720 | 900 |
| Remaining · 349 tasks, grid | 10,470 | 41,880 | 52,350 |
| Remaining · 349 tasks, endpoints | 10,470 | 8,376 | 18,846 |

These counts exclude model checks, preflight and transport retries. The [adapter probe](../src/skepticrl/agents/adapter_probe.py) protocol uses `prompt_logprobs=1` and `max_tokens=1`. Discard the generated token. The service still reads a long prompt and returns per-token scores for each name. Do not infer cost from the number of scored tokens alone.

Choose the full grid by default. An endpoint-only design can be declared before collection. For a budget-based choice, fix both USD inputs **before Smoke**. Use a single uninterrupted full-grid Smoke run. Multiply measured wall seconds for chats and scores separately by the corresponding formal-to-Smoke request ratios. Use the first affordable scope in order of grid, then endpoints. If neither fits, review the budget before collecting. The recommendation uses throughput alone and never launches another job. The estimate excludes setup, idle time, data preparation and other studies. Prompt lengths, concurrency, caches and network latency affect the extrapolation. A resumed Smoke run reports null throughput and no projection.

## Local rehearsal

Run in the project environment from the repository root. `--plan` needs neither checkpoints nor a GPU. Actual collection and replay require the `sft` extra and [pinned tokenizer files](sft-tokens.md#reproduce-on-cpu). Only missing local Dev manifests are generated on collection.

```bash
skepticrl sft-risk --backend vllm --profile remaining --plan
skepticrl sft-risk --backend vllm --profile remaining --scope endpoints --plan
skepticrl sft-risk --backend mock --collect
skepticrl sft-risk --backend mock
```

The fixture uses scripted decisions and synthetic name probabilities for all three labels. It checks request preparation, interruption handling, shape and reporting. Its numerical values have no scientific interpretation. The local full-grid rehearsal covered 10,470 decisions and 41,880 synthetic name scores. Replaying the archive reproduced all three aggregate files byte for byte.

## Verified model run

Use the **local client** with `TRAIN`, `LAUNCH`, `PROOF` and `URL` from the [same verified serving process](sft-evaluation.md#run-the-paired-evaluation-after-training). Keep the proof and both step-238 checkpoints for replay. Use the actual total hourly price and the budget chosen for this study if requesting a projection.

```bash
skepticrl sft-risk --backend vllm --profile smoke --workers 4 \
  --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" \
  --hourly-usd "$HOURLY_USD" --budget-usd "$RISK_BUDGET_USD" \
  --base-url "$URL" --collect
```

Omit both price flags if no projection is needed. Inspect `risk.json` and request rates. Decide the scope before collecting the formal results. The client locks that choice and worker count for the launch. Set `SCOPE=grid` or `SCOPE=endpoints` in the same terminal.

```bash
skepticrl sft-risk --backend vllm --profile remaining --scope "$SCOPE" --workers 4 \
  --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" \
  --base-url "$URL" --collect
```

Repeat the identical command on interruption. Each valid greedy reply is saved once. Each name is committed atomically, so a partially scored task can resume with the first missing candidate. A new launch gets a separate archive. Run a single writer per study. No model requests are made during sealed replay.

```bash
skepticrl sft-risk --backend vllm --profile remaining --scope "$SCOPE" --workers 4 \
  --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF"
```

Private files stay under `artifacts/bench/risk-v1/` by default. They include per-task calls, candidate token scores, a `paired-deltas.jsonl` file and a completion digest. Replay checks every identity, request grid, token count, file checksum and the final matrix, then re-executes the greedy actions. For Smoke replay retain the original price flags too. Only `risk.json`, `risk.md` and `risk.svg` are aggregate reports. `--out` changes their directory. The endpoint plot leaves unmeasured intermediate auxiliary levels blank.
