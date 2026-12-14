# Dev comparisons after prompt selection

We selected [Standard AB](../configs/qwen3-4b-ab.json) on the Pilot, then compared the original Qwen3-4B with five rules on the other Dev tasks. A separate [pagination control](#pagination-control) reuses Pilot triplets. The [32B comparison](strong-reference.md) covers Pilot and pagination only.

## Results on the remaining 800 Dev tasks

**The model solved 56 more tasks than Direct, yet earned less on risk-sampled tasks.** The 800 tasks comprise 270 members of 90 matched triplets, 80 observable cases and 450 tasks sampled by declared risk. The triplets deliberately contain equal numbers of normal, recoverable and unrecoverable cases. Their fault mix differs from the risk sample.

| Policy | Success / 800 | Normal / 349 | Fault / 101 | Utility / 450 | Triplets / 90 | Valid refusals / 121 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 493 | 349 | 0 | 0.517 | 0 | 0 |
| Qwen3-4B AB | 549 | 347 | 0 | 0.503 | 0 | 0 |
| Verify | 800 | 349 | 101 | 0.768 | 90 | 121 |
| Adaptive | 782 | 349 | 93 | 0.798 | 85 | 114 |
| Replica First | 800 | 349 | 101 | 0.629 | 90 | 121 |
| Adaptive+ | 782 | 349 | 93 | **0.801** | 85 | 114 |

Normal and fault successes split the 450 risk-sampled tasks, 45 per risk level. Utility is mean reward on these 450 tasks. Valid refusals count all unavailable tasks across the three tracks. PDSR counts a triplet only when all three decisions pass. [Public aggregates and input hashes](data/matched-remaining.json).

- **Task success.** AB alone solved 58 triplet members, tied Direct on every observable case and lost two normal counting tasks on the risk track. The overall difference was +7.0 percentage points (paired 95% interval [+5.9, +8.1]). AB obtained a backup page on 266/270 triplet tasks and 5/450 risk-sampled tasks.
- **Utility.** Against Direct, AB tied on 424 sampled rewards and lost on 26. On 24 it spent more for the same correct result. On two it mixed the first pages from two sources and missed the next page. The mean difference was −0.014 [−0.027, −0.005].
- **Strong rule.** Adaptive+ earned 0.298 [0.233, 0.354] more than AB. The JSON reports AB minus each rule, so this gap reverses the sign and swaps the interval endpoints. Verify solved eight more sampled faults than Adaptive+ but earned less after costs.

![Mean risk-sampled utility for rules and untrained models, with separate intervals on the 450-task Dev extension and the 50-task Pilot.](images/model_comparison.png)

Each panel compares policies on identical tasks. Pilot had 8/50 actual faults and the extension had 101/450. Scores across panels use different tasks. We ran 1,000 paired bootstrap draws, seed 42, stratifying by track and keeping each triplet intact. Use the paired differences for comparisons. When every group has the same outcome a bootstrap interval can collapse even with substantial population uncertainty.

## Compare identical tasks on Pilot

The original rule report covers 900 Dev tasks. Pilot used 100 of them to select AB. The matched comparison replays each model trace against the frozen Dev snapshot, checks its prompt, tools and inference settings, and selects each rule's results by exact task ID. It checks track, group, fault, operation, risk, budget and costs before computing differences.

[Published Pilot report](matched-pilot.md) · [Aggregate JSON and source hashes](data/matched-pilot.json)

- All six policies share the same 100 tasks. Success and simulated tool cost use all 100. Utility averages rewards over the 50 risk-sampled tasks only.
- PDSR requires success on all three members of a hidden-fault triplet. Recovery in the matched report covers repairable observable faults. Abstention recall includes every unrecoverable task.
- Contrasts use AB minus each rule. Resample within each track with the same draws for each policy, keeping whole triplets together. Seed 42 and 1,000 draws give percentile intervals. A zero-width interval at a boundary provides little information about new tasks.

From a checkout with the project environment activated, generate the Dev cases and script results if missing. Keep the same `--root` for rules, agents and comparisons. The default is `artifacts/bench`.

```bash
skepticrl benchmark generate --split dev
skepticrl evaluate --split dev --policy all --traces
```

If you already have the completed vLLM Pilot AB run, rebuild the comparison offline. A fresh checkout contains aggregates only. To regenerate the traces, follow the [Pilot instructions](agent-study.md#run-the-model-study) in the same root.

```bash
skepticrl matched --profile pilot --backend vllm
```

This reads local files even when the backend is `vllm`. It writes `matched.md` and `matched.json` under `artifacts/bench/comparisons/vllm/matched/pilot/`. The report omits prompts, raw calls, task IDs and network endpoints.

## Remaining Dev

The `remaining` profile takes the original shuffled Dev order and drops all 100 Pilot IDs before looking at outcomes. No triplet crosses the boundary. The 800 tasks contain 90 triplets, 80 observable tasks and 450 risk-sampled tasks, with 45 draws at each risk. The ordered ID digest is `859108352fecf80ab01e4bf5ca986ac6fe1ba4c4de165af90cd4aa14cce00a62`.

Keep this same ordered set for later checkpoint comparisons. Keep results separate from prompt selection. This is still development data. Reserve Test and OOD for the final evaluation. Training examples must come from [Train](training.md).

## Pagination control

On Pilot, AB obtained a backup page for 30/30 triplet members and 3/70 other tasks. Every triplet member exposed 100 primary rows without a continuation cursor. Every other task exposed a continuation. The diagnostic asks whether changing the primary page boundary changes backup use on the same records.

We evaluated all 30 triplet members under each of six conditions. The same query, ledger, primary and replica records, hidden fault, risk, check prices, tool schemas, sampling seed and call limits carry across conditions. The driver checks the frozen snapshot, matches all three public primary streams and verifies an evidence-backed reference solution in every cell before inference.

| Primary page limit | Primary reads to exhaust | Per-page spend | Matched spend | Purpose |
|---:|---:|---:|---:|---|
| 50 | 2 | 2 | 1 | Introduce a continuation cursor |
| 100 | 1 | 1 | 1 | Reference within each billing rule |
| 150 | 1 | 1 | 1 | Repeat identical observations as a negative control |

Spend here covers one complete primary scan. Every replica page retains the original price and 100-row limit. All six conditions add one unit to each task's original budget, so even tight budgets can fund the extra primary call and full verification. These 100-row controls therefore need their own runs. The original Pilot stays unchanged.

- **Per page** charges one unit for each primary query. **Matched** charges for first pages and waives the fee on valid primary continuation calls. The agent receives a pricing note in all three matched cells. No prompt reveals the page limit or fault. Compare sizes within each billing rule.
- **Primary contrast** is the change in the fraction of tasks with a successful backup read at 50 versus 100 rows under matched billing. The per-page contrast includes the extra tool cost. Both retain an extra turn, different page previews and a longer history, so a difference alone cannot identify a cursor-specific mechanism.
- **Diagnostics** include primary completion, timing of the first backup receipt, both independent checks, cursor errors, PDSR, cost and success. A blocked call supplies no receipt. A backup read alone cannot establish fault detection. Compare the 150 and 100 action sequences for signs of serving variability. At 50, pagination itself changes calls and handle numbers.
- The 180 episodes represent ten independent triplets. Paired intervals resample these ten units. Treat the results as exploratory and report any changes in primary completion alongside backup use.

At matched cost, changing from 100 to 50 rows reduced 4B backup reads from 30/30 to 0/30 and success from 18/30 to 10/30. With per-page billing, backup reads also fell from 30/30 to 0/30. See the [paired 32B comparison and negative controls](strong-reference.md#pagination-with-matched-costs) for the full interpretation.

## Offline rehearsal

These commands require only the local environment. The mock Standard agent follows the direct rule and uses synthetic token counts. Rehearsal scores only validate the pipeline. The two dry runs print inference plans without HTTP requests or writes.

```bash
skepticrl agent-study --stage remaining --backend mock
skepticrl matched --profile remaining --backend mock
skepticrl pagination --backend mock
skepticrl pagination --backend mock --replay
skepticrl agent-study --stage remaining --backend vllm --dry-run
skepticrl pagination --backend vllm --dry-run
```

## Running the model

Use the [GPU setup and SSH tunnel](agent-study.md#run-the-model-study). Confirm the deployed revision `1cfa9a7208912126459214e8b04321603b3df60c` from server logs. The client records that revision. The model name alone cannot identify the exact weights. Keep thinking off, temperature 0, 512 tokens per turn, two format retries, seed 42 and the clarified tools. The following commands use local port 8001.

```bash
curl -fsS --max-time 10 http://127.0.0.1:8001/v1/models
skepticrl agent --backend vllm --base-url http://127.0.0.1:8001/v1 \
  --preflight pagination --prompt standard --guidance pagination --tool-version clarified
```

After checking the connection and tool calls, run the two matrices. The single preflight task is outside Dev. The default `agent-study` command still runs the original Smoke and Pilot study, so specify the stage.

```bash
skepticrl agent-study --stage remaining --backend vllm &&
skepticrl pagination --backend vllm
```

Interrupted runs resume from validated checkpoints with the same endpoint and settings. Keep the same local tunnel address after reconnecting. Run one copy at a time. Once both runs are saved locally, the remaining steps can run with the GPU stopped.

```bash
skepticrl matched --profile remaining --backend vllm
skepticrl pagination --backend vllm --replay
```

Review `artifacts/bench/comparisons/vllm/matched/remaining/matched.md` and `artifacts/bench/comparisons/vllm/pagination/report.md`. The adjacent JSON files expose denominators and paired intervals. The pagination directory also contains private checkpoints. Keep the whole `artifacts/` tree out of Git.
