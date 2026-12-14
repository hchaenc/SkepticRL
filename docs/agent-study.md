# Week 2C.3 · Choosing a tool-use baseline

Can pagination examples and clearer tool descriptions work together? Use Smoke to diagnose changes in tool use, then compare three candidates on the same 100 Dev Pilot tasks. Run the commands from the repository root with the project environment activated.

| Arm | Run ID | Guidance | Tool version | Thinking | Compare with |
|---|---|---|---|---|---|
| Base | `qwen-v2` | baseline | baseline | off | Original control |
| A | `qwen-2c-pages` | pagination | baseline | off | Base for pagination examples |
| B | `qwen-2c-tools` | baseline | clarified | off | Base for tool descriptions and repair hints |
| C | `qwen-2c-enhanced` | enhanced | baseline | off | A for rewritten shared instructions, verification and review |
| D | `qwen-2c-thinking` | baseline | baseline | on | Base under the same generation limits |
| AB | `qwen-2c-ab` | pagination | clarified | off | A for tool changes and B for pagination examples |

The five historical Qwen3-4B Smoke runs contain **330 episodes** across 22 shared tasks and three strategies per arm. Week 2C.3 adds **366 episodes** in two stages.

- **Smoke** runs AB on those same 22 tasks with `standard`, `verify` and `double_pass` (66 episodes).
- **Pilot** runs A, B and AB with `standard` only (300 episodes). Each arm sees ten complete triplets, 20 observable tasks and 50 risk-sampled tasks. Pilot uses separate seeds from Smoke and belongs to full Dev. Keep Test and OOD untouched.

## Check the workflow offline

```bash
skepticrl agent-study --backend vllm --dry-run
skepticrl agent-study --backend mock
skepticrl agent-compare --backend mock --suite pilot
```

The dry run prints the plan without connecting or writing files. Both commands default to `mock`. Its scripted decisions and synthetic token counts test the pipeline only. Mock and vLLM results have separate directories.

If you have the five original runs, including traces, and their Dev fixtures locally, inspect them with `skepticrl agent-compare --backend vllm --suite history`. All `agent-compare` commands run offline, even when reading vLLM results.

## Run the model study

1. Follow the [GPU setup guide](agents.md#run-qwen3-4b-on-a-gpu) through vLLM installation. In the active vLLM environment on the GPU host, use these commands for the server launch to pin the historical weights.

   ```bash
   export MODEL_REVISION=1cfa9a7208912126459214e8b04321603b3df60c
   bash /workspace/serve_qwen.sh
   ```

2. Keep a local SSH tunnel open. Set `SSH_KEY`, `SSH_PORT` and `POD_IP` for the current Pod. The study uses local port **8001** and remote port **8000**. Skip this step if a launcher already owns that tunnel.

   ```bash
   ssh -i "$SSH_KEY" -p "$SSH_PORT" -N -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:8001:127.0.0.1:8000 "root@$POD_IP"
   ```

3. In a second local terminal, confirm the model name and check the revision printed by the server. The study defaults to the commit above. Client-side `--revision` only records the deployed version. The client cannot switch weights. Run a clean three-page preflight outside Dev, then launch Smoke.

   ```bash
   curl -fsS http://127.0.0.1:8001/v1/models
   skepticrl agent --backend vllm --base-url http://127.0.0.1:8001/v1 \
     --preflight pagination --prompt verify --guidance pagination --tool-version clarified
   skepticrl agent-study --backend vllm --stage smoke
   ```

4. Check the saved Smoke report for truncation, tool parsing and pagination. With all five historical runs available, use `skepticrl agent-compare --backend vllm --suite smoke` to compare all six arms by strategy. Pilot can run independently of those historical files.

   ```bash
   skepticrl agent-study --backend vllm --stage pilot
   ```

The default `--stage all` runs both stages sequentially. Each run saves traces and checksummed checkpoints. Repeat the same command to resume after an interruption. Completed checkpoints are reused. You can change `--workers` (default 2) or `--resamples` without new model calls for completed tasks. If you change `--base-url` or the deployed revision, use a fresh `--root` and pass it to both commands. After the reports are saved locally, stop the rented GPU in the provider console.

## Compare and record a decision

```bash
skepticrl agent-compare --backend vllm --suite pilot
```

The comparison replays complete runs and checks the shared tasks, model revision, prompts, tools and budgets. By default it writes to `artifacts/bench/comparisons/<backend>/<suite>/`. Use `--out` to choose another directory. Start with `comparison.md` and `success-cost.svg`, inspect the arm summaries in `summary.csv` and individual outcomes in `tasks.csv`, and use `comparison.json` for paired estimates and provenance.

- **Expected utility** averages rewards on risk-sampled tasks only. **Paired decision success (PDSR)** counts triplets where all three decisions succeed, divided by the number of triplets.
- **Recovery** covers recoverable observable faults. **Abstention recall** covers unrecoverable tasks. **Pagination completion** requires at least one visible next cursor to enter the denominator. **Verification** requires both independent count and primary freshness receipts.
- Success, mean simulated tool cost, token usage, verification, format errors and truncations use all episodes of each strategy. An episode with multiple format errors counts once in the error rate. An empty denominator gives an undefined rate.

The paired bootstrap resamples each track separately, preserving whole triplets and using identical draws across arms. The default 1,000 draws with seed 42 give 95% percentile intervals for success, utility, PDSR, mean cost and their paired differences. Differences are right minus left. Wins count tasks only the right arm solved. Adjust `--bootstrap-seed` or use `--resamples 0` to skip intervals.

Review utility and PDSR together. On Pilot, one triplet changes PDSR by ten percentage points. Inspect individual regressions in `tasks.csv` and weigh cost and tool reliability when differences are small. The tool leaves the choice to the reviewer. After all three real Pilot runs have passed replay, record the reviewed arm explicitly. For example, if the choice is AB, run the following command.

```bash
skepticrl agent-compare --backend vllm --suite pilot --freeze AB
```

The comparison directory now contains `frozen-config.json` with the selected arm (`A`, `B` or `AB`), its settings and the configuration and episode hashes for each of the three runs. Use a separate `--out` directory if the choice or evidence changes. Mock and Smoke results cannot be frozen.

## Handoff to Week 3

Keep the chosen Standard instructions, tool definitions, decoding limits and thinking setting fixed for the Base, SFT and GRPO evaluations. The Dev trajectories in this study are diagnostic only. The following steps are planned for training.

1. Generate new examples from Train seeds. Give the teacher only the public observations and use hidden labels after the episode for grading. Replay a small batch before scaling to roughly 2,000 accepted examples.
2. Record correctness, evidence validity, execution cost and reward separately. Require correct decisions with valid evidence and reject trajectories costing more than twice the reference policy on the same task.
3. Aim for comparable numbers of clean, recoverable and unrecoverable cases across budgets and risks. Include cheap direct answers, cursor use within one source, recovery after a discrepancy and justified abstention when recovery fails.
4. After SFT, sample eight trajectories per Dev task in a separate diversity check. Inspect distinct action sequences, within-task reward variation, mixed outcomes and groups with only cost variation before starting GRPO.
