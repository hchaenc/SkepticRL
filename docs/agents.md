# Evaluating tool-using agents

The local driver owns the simulated store, tool execution, grading and checkpoints. A model server receives just the public question, tool definitions and the current conversation. The default backend is an offline fixture.

The [Qwen3-4B study guide](agent-study.md) covers all 696 Dev episodes, paired intervals and offline replay. The [Dev report](qwen3-dev.md) explains the selection of [AB with Standard](../configs/qwen3-4b-ab.json) as the baseline for [training comparisons](training.md).

## Local check

From the repository root with the project environment activated, run the following commands.

```bash
skepticrl agent --preflight --prompt double_pass
skepticrl agent --preflight pagination --prompt verify --guidance pagination
skepticrl agent --preflight top_k --prompt verify --tool-version clarified
skepticrl agent --backend mock --profile smoke --prompt all --workers 4 --traces --run-id mock-2c
skepticrl agent-audit artifacts/bench/v0.1/smoke/agents/dev/smoke/mock/mock-2c/all
skepticrl agent --backend mock --profile pilot --prompt all --workers 4 --traces --run-id mock-2c
```

Preflight runs one clean example outside Dev and prints settings, actions, outcome, behavior flags, format errors and token counts. Choose `single` (default, one-page sum), `pagination` (three-page count) or `top_k` (five ordered IDs). An unrecovered format error exits nonzero. A valid but wrong decision is still a model outcome. Preflight saves no files. The batch commands generate missing Dev fixtures or verify the existing manifests.

| Profile | Hidden triplets | Observable tasks | Sampled risk tasks | Tasks per prompt |
|---|---:|---:|---:|---:|
| `smoke` | 2 | 6 | 10 | 22 |
| `pilot` | 10 | 20 | 50 | 100 |
| `remaining` | 90 | 80 | 450 | 800 |
| `full` | 100 | 100 | 500 | 900 |

Smoke uses separate seeds. Pilot takes five triplets per hidden fault family, six observable controls, seven conflicts, seven duplicate cases and five samples per published risk. It follows the shuffled Dev order within each stratum, before inspecting any sampled outcome. Pilot is a subset of full Dev. Keep Test and OOD for later comparisons.

`remaining` preserves the full Dev order after removing every Pilot task. Use the [Dev extension guide](dev-extension.md) to run the frozen AB configuration, compare it with the five policies on the same IDs and run the separate pagination diagnostic.

## What the three prompts measure

| Prompt | Model instructions | Offline fixture behavior |
|---|---|---|
| `standard` | Follow the tool and evidence contract. Choose when to verify. | Replay the direct rule. |
| `verify` | Check count and freshness. Investigate discrepancies on the replica. | Replay the verify rule. |
| `double_pass` | Propose a decision, then review the evidence and confirm or revise it. | Replay the verify rule, then repeat the held decision. |

The fixture reconstructs a script from public messages. Synthetic tokens and scripted scores exercise the protocol only. Interpreting them as model results would be misleading.

The first syntactically valid terminal proposal in double-pass is held without calling the grader. The driver returns a review instruction under the same tool call ID. The second pass can call further tools and reuse receipts. Its next submission or abstention is final. Both passes share one ledger, tool budget, 20 calls and 4,096 generated tokens. A draft costs one call and the tokens used to generate it. It incurs no tool fee. This design measures review within a fixed budget.

## Diagnostic controls

Keep the same 22 smoke tasks and three strategies. Change one setting at a time with a fresh run ID. Each row below starts from the original configuration.

| Question | CLI change | What changes |
|---|---|---|
| What did the original model do? | Defaults | Original instructions, original tools, thinking off. Replay the saved baseline if available. |
| Do examples help with pagination? | `--guidance pagination` | Append two examples showing how to follow a cursor on its source and start a separate replica read. |
| Does more explicit guidance help? | `--guidance enhanced` | Include the examples and rewrite the shared instructions, verification steps and draft review. |
| Are tool descriptions ambiguous? | `--tool-version clarified` | Clarify descriptions and explain the extra `k` argument on a failed `compute(op="top_k")`. The result size is fixed at five. The schema and retry costs stay the same. |
| Does thinking help within the existing budget? | `--thinking on` | Request the thinking template from vLLM. Check truncations and tool parsing before interpreting scores. |

The combined AB arm uses `--guidance pagination --tool-version clarified`. Compare AB with A to measure the added effect of tool changes, and with B to measure the added effect of pagination examples. Thinking runs are diagnostics only. They still use temperature zero and the same token caps. Verify server support with a preflight before a batch. A larger-model control also needs the corresponding weights deployed and the correct model and revision recorded.

## Offline replay

Use the report directory of a completed run saved with `--traces`. For example, the original Qwen3-4B results can be inspected locally if those files are present.

```bash
skepticrl agent-audit artifacts/bench/v0.1/smoke/agents/dev/smoke/vllm/qwen-v2/all
```

Add `--json` for counts and rates. If the Dev fixtures live elsewhere, set `--root` to the benchmark root used by the original run. Replay checks the saved configuration, episode and trace hashes, task selection, observations and grades. It prints results without contacting a model or rewriting the run. Raw traces and checkpoints stay local.

## Evaluation protocol

All three Qwen3-4B stages use the same settings for the main comparison. Evaluate the base, SFT and GRPO checkpoints on the same task IDs with the same prompt for a training comparison. Report prompt variants separately. Siblings get fresh conversations and a common inference seed independent of their ledger seed.

| Setting | Base · SFT · GRPO |
|---|---|
| Chat template | `enable_thinking=False` |
| Evaluation temperature | 0 |
| Tokens | 512 per response, 4,096 generated per episode |
| Calls | 20 per episode, at most 3 identical tool dispatch attempts |
| Format retries | 2 per episode across both passes |
| Cost penalty | λ = 0.5 |

The [protocol constants](../src/skepticrl/agents/protocol.py) drive requests and run metadata. Use the same non-thinking template for future SFT data preparation and GRPO rollouts. Training can sample at a different temperature to explore alternative actions. SFT and GRPO training are still planned. Mock and compatible backends do not set a thinking flag and cannot establish a controlled Qwen comparison.

### Format repair

The driver validates exactly one completed tool call and its public JSON schema before tool execution or draft review. A missing call, multiple calls, incomplete output, duplicate JSON keys, an unknown tool or malformed arguments count as one format error. Only a generic correction, a public error description and remaining limits are sent back. No rejected call is executed or replayed. The driver never returns a grade, a correct value or a suggested tool choice.

Each malformed response consumes one call and its generated tokens without creating a receipt or charging a tool fee. Every replacement response also consumes a call and tokens. The two retries are shared across all turns, including double-pass review. A third malformed response ends with `format_error` and −1. If a hard limit prevents an otherwise available retry, the episode ends with `budget_exhausted` and −0.5.

A well-typed but unknown handle, invalid cursor or wrong filter value is a decision error. A dispatched tool rejecting these arguments ends with `invalid_action` and −1. Wrong answers, invalid evidence and wrong abstentions keep their original grades. All are final decisions without a format retry. A tool that exceeds the remaining execution budget still returns its ordinary warning and the agent can choose a cheaper action.

Use `--format-retries 0` or `1` on a separate run ID for ablations. The independent `--retries` option controls HTTP failures. Transport retries neither consume format allowances nor create model scores.

### Reporting

The report includes rates and episode counts by prompt. In `metrics.json`, see `format_metrics[prompt]` for the combined cohort and `tracks[track][prompt].format_metrics` for each track. Empty denominators are shown as an em dash and stored as JSON null.

| Rate | Numerator | Denominator |
|---|---|---|
| First response valid | First response passed the public format check | All episodes |
| Any format error | At least one malformed response | All episodes |
| Format recovery | Every run of malformed replies was followed by a valid response | Episodes with a format error |
| Terminal format error | Final outcome was `format_error` | All episodes |
| Conditional decision success | Successful episodes with no format errors | Episodes with no format errors |
| Overall success | All successful episodes | All episodes |

Recovery only establishes valid syntax. A recovered answer can still be wrong. Conditional success is diagnostic because different models can qualify on different subsets. Keep all episodes in headline metrics, including all three siblings in paired decision success and all sampled tasks in expected utility. Token costs include every returned generation, including repaired and truncated replies.

### Behavior metrics

New runs compute these flags after each episode, even without saved traces. Find the rates and counts in `metrics.json` under `behavior_metrics[prompt]` and `tracks[track][prompt].behavior_metrics`. An empty denominator gives JSON null.

| Metric | How to read it |
|---|---|
| Page follow-up and pagination completion | Among episodes with at least one visible next cursor, follow-up requires one successful continuation. Completion requires following every issued cursor on its own source through the last page of every paginated source opened. A silent omission with no visible cursor cannot create a pagination opportunity. |
| Cursor errors and replica reads | Among all episodes, count unknown or cross-source cursors and successful replica reads separately. |
| Verification | Among all episodes, count an independent count receipt, primary metadata receipt and both together. These rates measure evidence collection. They do not establish that the model interpreted the evidence correctly. |
| New evidence and draft copies | Among held drafts, count reviews that obtain an unseen page, count or source metadata. Rereading a page or recomputing adds no evidence. An exact copy repeats the same terminal tool and arguments. |
| Corrections and regressions | Replay the draft with the evidence available when proposed. Report final successes among failed drafts and final failures among successful drafts. The model never sees the replay grade. |

## Run Qwen3-4B on a GPU

Only the server needs a GPU. Keep the project and results on the local computer. The [server script](../scripts/serve_qwen.sh) binds to loopback, resolves the model revision and checks CUDA BF16 support. It uses the [Qwen vLLM tool-calling configuration](https://qwen.readthedocs.io/en/latest/deployment/vllm.html) and [vLLM server options](https://docs.vllm.ai/en/stable/cli/serve/). The client sends temperature zero and disables thinking by default for all three prompts.

Inspect the launch command locally with `bash scripts/serve_qwen.sh --dry-run`. This step performs no model download. The following live commands are for an allocated GPU only. The standalone example uses local port 8000 and separate run IDs. For the [full study](agent-study.md#run-the-model-study), follow steps 1 and 2, then return to that guide for the tunnel on port 8001.

1. On a Pod with [SSH over exposed TCP](https://docs.runpod.io/pods/configuration/use-ssh), use the mapped SSH port and key from the Connect tab. Leave port 8000 private. From the Mac, copy only the launcher. Substitute your own SSH values.

   ```bash
   scp -i "$SSH_KEY" -P "$SSH_PORT" scripts/serve_qwen.sh "root@$POD_IP:/workspace/"
   ```

2. On the GPU host, check the driver with `nvidia-smi`. The RTX 4090 study used Python 3.12, vLLM 0.33.0, CUDA 13 wheels and a pinned model revision. Disabling the FlashInfer sampler avoided a compilation error on that host. These commands assume `uv` is available. For other drivers, check the [vLLM GPU installation instructions](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

   ```bash
   cd /workspace
   nvidia-smi
   uv venv --python 3.12 .venv-vllm
   source .venv-vllm/bin/activate
   uv pip install 'vllm==0.33.0' --torch-backend=cu130
   export VLLM_USE_FLASHINFER_SAMPLER=0
   export MODEL_REVISION=1cfa9a7208912126459214e8b04321603b3df60c
   bash serve_qwen.sh
   ```

   Record the printed commit and vLLM version. On a later launch, set `MODEL_REVISION` to that commit before starting the script. The server uses BF16, a 16,384-token context and up to four concurrent sequences. Adjust concurrency if memory is tight.

3. In a separate Mac terminal, keep this tunnel open while evaluating.

   ```bash
   ssh -i "$SSH_KEY" -p "$SSH_PORT" -N -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:8000:127.0.0.1:8000 "root@$POD_IP"
   ```

4. From the activated project environment on the Mac, run the preflight, then inspect the smoke report before starting the pilot. Set `REVISION` to the commit printed by the launcher. The client records this label and cannot change the weights on a running server.

   ```bash
   skepticrl agent --backend vllm --preflight pagination --prompt verify --guidance pagination
   skepticrl agent --backend vllm --profile smoke --prompt all --workers 2 \
     --guidance pagination --revision "$REVISION" --run-id example-pagination --traces
   skepticrl agent --backend vllm --profile pilot --prompt all --workers 4 \
     --guidance pagination --revision "$REVISION" --run-id example-pagination --traces
   ```

   The default URL is `http://127.0.0.1:8000/v1` and the default model is [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B). If many episodes end on the first turn, inspect tool parsing, chat template and the 512-token per-turn generation cap before scaling up. The full three-prompt run has 2,700 episodes. Each profile has its own cache. Stop the rented Pod when finished.

## Resume and inspect

Week 2C.1 adds `guidance` and `tool_version` to the saved configuration. Keep older IDs such as `qwen-v2` for offline replay. Start new batches with a fresh ID even when using the original prompt and tool descriptions.

Repeat the same command after an interruption. Each finished episode gets a checksummed checkpoint. The interrupted episode restarts with a fresh environment. Retries cover transient HTTP errors and connection failures. If a request still fails, the driver stops scheduling new episodes. An incomplete matrix produces no new report. The `orders-agent-v2` fingerprint includes the protocol version, format retry cap, correction prompt, tool schema, generation settings and episode limits. Use a new `--run-id` after any change to those settings, the model, revision, endpoint, prompt template, trace setting or seed. Week 2B checkpoints stay on disk under their original IDs and cannot be resumed as v2. A single prompt can be expanded to `--prompt all` with the same ID. Worker count, prices and bootstrap draws may change without new inference.

Results live under `artifacts/bench/v0.1/{smoke|full}/agents/dev/<profile>/<backend>/<run-id>/`. Pilot reads from the full split. Each prompt selection has a report directory such as `all/`.

| File | Contents |
|---|---|
| `config.json` at run root | Model settings, split manifest, hashes of the cohort, templates and tools |
| `episodes.jsonl` | Stable prompt and task order with post-hoc labels, scores and token usage |
| `traces.jsonl.gz` | Optional model turns and environment events. Includes private grading data. Keep local. |
| `metrics.json` and `report.md` | Metrics by track, confidence intervals, format and behavior diagnostics and inference usage |
| `run.json` | Completed matrix size, prompts and artifact checksums |

For a reference model supporting the same Chat Completions tools, select `--backend compatible --prompt verify --base-url ... --model ...`. This omits vLLM-specific template settings and the seed. The endpoint must accept temperature zero and report input and output usage. Set `SKEPTICRL_API_KEY` privately in the environment if required. Use HTTPS for remote endpoints. Supply `--usd-per-million INPUT OUTPUT` to estimate charges for completed responses. Rental time, discounts, interrupted episodes and unreported retries are outside that estimate. Simulator cost stays in tool units. No paid service is contacted by the default commands.
