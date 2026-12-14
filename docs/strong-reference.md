# Qwen3-32B reference experiment

We ran the original Qwen3-32B under the same Standard AB instructions as the [4B Pilot](matched-pilot.md). Both models struggled with hidden faults and neither produced an evidence-backed refusal. We will use 32B as a reference and [scripted policies as the first teachers](teacher-selection.md).

## Results on the same 100 Pilot tasks

| Policy | Success / 100 | Utility / 50 | Faults / 8 | Observable recovery / 14 | Valid refusals / 11 | PDSR / 10 | Cost / task |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B | 67 | 0.601 | 0 | 7 | 0 | 0 | 4.08 |
| 32B | 66 | 0.676 | 1 | 8 | 0 | 0 | 2.55 |
| Adaptive+ | 98 | 0.853 | 8 | 14 | 10 | 9 | 9.64 |
| Verify | 100 | 0.791 | 8 | 14 | 11 | 10 | 12.26 |

Utility and actual faults use the risk sample. Cost is mean simulated tool spend over all 100 tasks. Both models solved 62 tasks, 4B alone solved five, and 32B alone solved four. The 32B success difference was −1 percentage point (paired 95% interval [−6, +5]). Both had zero format errors and zero truncated episodes. [All policies, diagnostics and paired intervals](data/strong-reference.json).

**Why the utility gain is fragile.** The mean difference on the 50 sampled tasks was +0.075 [0.000, 0.181], rounded to three decimals. Rewards tied on 47 tasks. Reviewing the differing traces showed that a normal counting task (+0.0391) and a truncated top-five query (+0.0335) accounted for 96.5% of the gain. A cheaper correct answer added +0.0026. With only eight sampled faults, this Pilot gives limited evidence about how either model will handle future ones.

**Where the cost went.** Across the 30 triplet members, tool spend fell from 202 to 30 because 32B relied on the primary source. It also lost three recoveries. On the remaining 70 tasks, spend rose from 206 to 225. Lower overall cost hides the loss of verification on triplets.

**What 32B did well.** In one top-five query both models returned the correct IDs using the same sequence of tool names. The 4B merge kept the conflicting primary records alongside the backup pages. The 32B merge used the clean backup pages alone. Only the latter had valid evidence. An audit of demonstration quality needs arguments and receipt provenance as well as final answers.

## Pagination with matched costs

We varied the primary page size on the same ten Pilot triplets under [two billing rules](dev-extension.md#pagination-control). For matched billing, a full primary scan costs one unit. Each row below contains the same 30 decisions. Both models completed all primary reads. Neither passed a full triplet.

![At matched cost, smaller pages reduced 4B backup use and increased 32B backup use. The corresponding changes in task success were smaller.](images/pagination_sensitivity.png)

| Model | Rows per page | Backup reads | Normal solved | Recovered | Valid refusals | Total solved | Mean cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B | 100 | 30/30 | 10/10 | 8/10 | 0/10 | 18/30 | 7.40 |
| 4B | 50 | 0/30 | 10/10 | 0/10 | 0/10 | 10/30 | 1.00 |
| 32B | 100 | 0/30 | 10/10 | 0/10 | 0/10 | 10/30 | 1.00 |
| 32B | 50 | 13/30 | 7/10 | 5/10 | 0/10 | 12/30 | 4.30 |

For **50 minus 100 rows**, backup use changed by −100 percentage points for 4B and +43.3 [+13.3, +73.3] for 32B. The contrast between those two changes was +143.3 [+113.3, +173.3] points. Success changed by −26.7 [−33.3, −16.7] and +6.7 [−13.3, +23.3] points respectively. For 32B, five extra recoveries came with three lost normal tasks. A backup read alone does not demonstrate fault detection.

With 150 rows the same primary records fit on one page. At matched cost both models reproduced their 100-row action sequences. Under per-page billing, 32B changed one sequence in this control. The 50-row backup shifts had the same direction under both billing rules. Previews, merge steps, turn count and context length also changed. The experiment cannot isolate the cursor as the cause.

### Limits of the comparison

- AB was selected using Pilot. 32B did not run on the [800 other Dev tasks](dev-extension.md). The findings apply to these checkpoints, settings and simulated order queries.
- Each model ran 180 pagination episodes, representing ten independent triplets. Paired bootstrap intervals resample whole triplets jointly across conditions (1,000 draws, seed 42). A constant sample can yield a zero-width interval.
- The risk-by-pagination interaction remains untested. A future matched diagnostic will hold prices, budgets and records fixed. Test and OOD are reserved.

## Reproduction settings

| Setting | Original Pilot | Reference |
| --- | --- | --- |
| Model | Qwen/Qwen3-4B | [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) |
| Hugging Face revision | `1cfa9a7208912126459214e8b04321603b3df60c` | `9216db5781bf21249d130ec9da846c4624c16137` |
| Local vLLM port | 8001 | 8002 |
| Pilot run ID | `qwen-2c-ab` | `qwen-2e-32b-ab` |
| Comparison folder under `artifacts/bench/comparisons/vllm/` | current directory | `qwen3-32b/` |

Both use Standard AB (pagination guidance and clarified tools), thinking off, BF16, temperature 0, 512 tokens per turn, seed 42, at most two format retries per episode and two client workers. The model has access only to public observations. The 32B launcher caps concurrent sequences at two for memory headroom. The original 4B server allowed four. Hardware and serving differences can affect outputs.

## Before renting a GPU

Run these commands in the project environment. Dry runs print the 100 and 180 episode plans without writing files or contacting a server. The last command checks existing 4B inputs, scripts and all six pagination cells offline. It does not require any 32B data.

```bash
MODEL_ID=Qwen/Qwen3-32B bash scripts/serve_qwen.sh --dry-run
skepticrl agent-study --stage reference --backend vllm --dry-run
skepticrl pagination --model Qwen/Qwen3-32B --backend vllm --dry-run
skepticrl reference-report --check
```

Private run archives are excluded from Git. A fresh clone needs the Dev manifest, five [scripted runs](benchmark.md), a traced Standard AB Pilot at the 4B revision and the [4B pagination control](dev-extension.md) for a real comparison. The two reference evaluations can also run independently. Use the same `--root` for all inputs. Published summary tables cannot replace the replay archives.

### CPU rehearsal on a fresh clone

Use a separate root. Both labels below run the same scripted fixture. The comparison exercises the code path without producing evidence about either model.

```bash
root=artifacts/reference-rehearsal
skepticrl benchmark generate --split dev --root "$root"
skepticrl evaluate --split dev --policy all --root "$root" --resamples 0
skepticrl agent --profile pilot --prompt standard --guidance pagination \
  --tool-version clarified --backend mock --run-id qwen-2c-ab --traces --root "$root"
skepticrl pagination --backend mock --root "$root"
skepticrl agent-study --stage reference --backend mock --root "$root"
skepticrl pagination --model Qwen/Qwen3-32B --backend mock --root "$root"
skepticrl reference-report --backend mock --root "$root"
```

## Serve and evaluate

To repeat the 32B run, use one 96 GB GPU with space for approximately 66 GB of weights plus caches. A 120 GB workspace and 50 GB container disk leave room for dependencies and downloads. Use an isolated vLLM environment on the GPU host. The previous study used vLLM 0.33.0. Keep the server on loopback. In a shell on the GPU host with this repository or a copy of the launcher, run

```bash
MODEL_ID=Qwen/Qwen3-32B bash scripts/serve_qwen.sh
```

Confirm the resolved revision in the startup log against the table. Forward local port 8002 to the remote loopback port 8000 over SSH. The client checks the served name before inference and on each completion. The model listing alone cannot attest to the loaded revision. The CLI records the pinned revision. Use the reviewed launcher and confirm its log before evaluation.

Run the commands below on the **local** machine. The preflight is a separate clean pagination fixture outside Dev, with no saved scores. Inspect the actions, finish reason, errors and truncations before starting the Pilot. A wrong answer in a well-formed call is a decision outcome. A server error or wrong model should be resolved before the batch.

```bash
skepticrl agent-study --stage reference --backend vllm --preflight
skepticrl agent-study --stage reference --backend vllm
skepticrl pagination --model Qwen/Qwen3-32B --backend vllm
```

Run the first batch once for 100 tasks and the second for 180 episodes. Each episode can involve multiple model calls. Both batches save checkpoints locally. Repeat the interrupted command with the same local URL and settings to resume. The default `agent-study` retains the original 366-episode study. The default `pagination` targets 4B. The reference never runs the remaining 800 tasks, Train, Test or OOD.

Once the runs have finished, release rented compute when no longer needed. The reports below need only the local files.

## Offline reports

```bash
# Optional early report once both Pilot archives exist
skepticrl reference-report --pilot-only

# Full report after both pagination controls
skepticrl reference-report
```

Open `artifacts/bench/comparisons/vllm/qwen3-32b/reference.md` and `reference.json`. The early report uses `pilot.md` and `pilot.json`. Full reports replay both models from the original Pilot archives and pagination checkpoints, verify the pinned settings and match all five scripts by task identity. The JSON contains aggregates and input fingerprints. Keep raw messages, checkpoints and traces private.

- **Pilot** covers 10 triplets, 20 observable cases and 50 risk-sampled tasks. Utility uses only the last 50. Compare paired differences in utility, success, tool cost and complete-triplet success. Intervals use the same stratified draws for all policies.
- **Pagination** repeats the same 10 Pilot triplets under three page sizes and two billing rules. Keep these results separate. The main comparison is the 50-row rate minus the 100-row rate under matched billing, then the 32B change minus the 4B change. Resample whole triplets jointly across all four cells. A reduction in page sensitivity can coincide with an agent always or never checking the backup. Inspect costs, completion, evidence, recovery and the 150-row control.
- **Teacher review** covers tool errors, observable recovery, evidence-backed abstention, sampled faults, clean cost and extra checks by declared risk. Inspect successful and failed traces before deciding how to combine model and scripted demonstrations. Dev was used for prompt selection and includes only eight sampled faults. Keep conclusions exploratory and generate any training demonstrations on independent Train seeds.
