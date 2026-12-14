# Qwen3-32B reference experiment

The question is whether a larger model can handle hidden faults, abstain with evidence and control tool costs under the same instructions as the [4B Pilot](matched-pilot.md). The reference is a candidate teacher. Its scores and suitability are unknown until the runs finish.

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

For the planned run use one 96 GB GPU with space for approximately 66 GB of weights plus caches. A 120 GB workspace and 50 GB container disk leave room for dependencies and downloads. Use an isolated vLLM environment on the GPU host. The previous study used vLLM 0.33.0. Keep the server on loopback. In a shell on the GPU host with this repository or a copy of the launcher, run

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
