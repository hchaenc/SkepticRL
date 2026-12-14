# Reproduce the Qwen3-4B Dev study

We selected [AB with Standard](../configs/qwen3-4b-ab.json) for future comparisons. It earned the highest Pilot mean reward on the risk-sampled tasks, but missed all eight faults in that subset. See the [Dev report](qwen3-dev.md) for uncertainty and failure cases. Run local commands from the repository root with the project installed in an activated virtual environment.

| Arm | Run ID | Guidance | Tool version | Thinking | Compare with |
|---|---|---|---|---|---|
| Base | `qwen-v2` | baseline | baseline | off | Original control |
| A | `qwen-2c-pages` | pagination | baseline | off | Base for pagination examples |
| B | `qwen-2c-tools` | baseline | clarified | off | Base for tool descriptions and repair hints |
| C | `qwen-2c-enhanced` | enhanced | baseline | off | A for rewritten shared instructions, verification and review |
| D | `qwen-2c-thinking` | baseline | baseline | on | Base under the same generation limits |
| AB | `qwen-2c-ab` | pagination | clarified | off | A for tool changes and B for pagination examples |

The study covers **696 Dev episodes**. Each arm sees the same tasks within its cohort.

- **Historical Smoke** runs Base, A, B, C and D on 22 tasks with `standard`, `verify` and `double_pass` (330 episodes).
- **Combined Smoke** runs AB on those same tasks and strategies (66 episodes).
- **Pilot** runs A, B and AB with `standard` only (300 episodes). Each arm sees ten complete triplets, 20 observable tasks and 50 risk-sampled tasks. Pilot uses separate seeds from Smoke and belongs to full Dev. Keep Test and OOD untouched.

## Check the workflow offline

```bash
skepticrl agent-study --backend vllm --dry-run
skepticrl agent-study --backend mock
skepticrl agent-compare --backend mock --suite pilot
```

The dry run prints the 366-episode plan without connecting or writing files. The offline mock tests the pipeline with scripted decisions and synthetic token counts. Mock and vLLM results have separate directories.

All `agent-compare` commands run offline. Raw traces stay local. A fresh checkout includes aggregate results and requires new inference to reproduce the full replay.

## Run the model study

1. Follow steps 1 and 2 of the [GPU setup guide](agents.md#run-qwen3-4b-on-a-gpu) to launch the pinned Qwen3-4B server. Use the tunnel below for this study.

2. Keep a local SSH tunnel open. Set `SSH_KEY`, `SSH_PORT` and `POD_IP` for the current Pod. The study uses local port **8001** and remote port **8000**. Skip this step if a launcher already owns that tunnel.

   ```bash
   ssh -i "$SSH_KEY" -p "$SSH_PORT" -N -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:8001:127.0.0.1:8000 "root@$POD_IP"
   ```

3. In a second local terminal, confirm the model name and check the revision printed by the server. Client-side `--revision` only records the deployed version. Set a fresh root to keep earlier results intact. Reuse these variables in the same shell for the remaining steps. The preflight uses a clean three-page fixture outside Dev.

   ```bash
   STUDY_ROOT=artifacts/qwen3-reproduction
   STUDY_URL=http://127.0.0.1:8001/v1
   REVISION=1cfa9a7208912126459214e8b04321603b3df60c
   curl -fsS "$STUDY_URL/models"
   skepticrl agent --backend vllm --base-url "$STUDY_URL" \
     --preflight pagination --prompt verify --guidance pagination --tool-version clarified
   ```

4. Reproduce the five historical Smoke arms. Skip this step if `STUDY_ROOT` already contains those runs and their traces, or if you only need Pilot.

   ```bash
   skepticrl_history_smoke() {
     skepticrl agent --root "$STUDY_ROOT" --backend vllm --base-url "$STUDY_URL" \
       --revision "$REVISION" --profile smoke --prompt all --workers 2 --traces "$@"
   }
   skepticrl_history_smoke --run-id qwen-v2 &&
   skepticrl_history_smoke --run-id qwen-2c-pages --guidance pagination &&
   skepticrl_history_smoke --run-id qwen-2c-tools --tool-version clarified &&
   skepticrl_history_smoke --run-id qwen-2c-enhanced --guidance enhanced &&
   skepticrl_history_smoke --run-id qwen-2c-thinking --thinking on
   ```

5. Run AB Smoke and all three Standard Pilot arms. To run a single stage, append `--stage smoke` or `--stage pilot`.

   ```bash
   skepticrl agent-study --root "$STUDY_ROOT" --backend vllm \
     --base-url "$STUDY_URL" --revision "$REVISION"
   ```

Repeat an interrupted command with the same settings to reuse verified checkpoints. Changing the endpoint or model revision requires a fresh root. Once all local reports are saved, stop the rented GPU if no other job needs it.

## Compare and record a decision

Pilot requires three complete Standard runs. Smoke requires all six Smoke arms. The export reads both suites. Keep the project environment active and set `STUDY_ROOT` to the directory used during inference.

```bash
STUDY_ROOT=artifacts/qwen3-reproduction
skepticrl agent-compare --root "$STUDY_ROOT" --backend vllm --suite pilot
skepticrl agent-compare --root "$STUDY_ROOT" --backend vllm --suite smoke
python scripts/benchmark_snapshot.py --root "$STUDY_ROOT" --out "$STUDY_ROOT/qwen3-dev.json"
```

The comparison replays each run and checks shared tasks, model revision, prompts, tools and budgets. Open `$STUDY_ROOT/comparisons/vllm/<suite>/comparison.md` for results, `tasks.csv` for individual outcomes and `comparison.json` for paired estimates. Use `--suite history` for the original five arms. Compare your export with the [published aggregates](data/qwen3-dev.json). Runtime and endpoint differences can change file hashes.

- **Expected utility** averages rewards on risk-sampled tasks only. **Paired decision success (PDSR)** counts triplets where all three decisions succeed, divided by the number of triplets.
- **Recovery** covers recoverable observable faults. **Abstention recall** covers unrecoverable tasks. **Pagination completion** requires at least one visible next cursor to enter the denominator. **Verification** requires both independent count and primary freshness receipts.
- Success, mean simulated tool cost, token usage, verification, format errors and truncations use all episodes of each strategy. An episode with multiple format errors counts once in the error rate. An empty denominator gives an undefined rate.

The paired bootstrap resamples each track separately, preserving whole triplets and using identical draws across arms. The default 1,000 draws with seed 42 give 95% percentile intervals for success, utility, PDSR, mean cost and their paired differences. Differences are right minus left. Wins count tasks only the right arm solved. Adjust `--bootstrap-seed` or use `--resamples 0` to skip intervals.

Review utility and PDSR together. One Pilot triplet changes PDSR by ten percentage points. Inspect regressions in `tasks.csv` and weigh cost and tool reliability when differences are small. To record the published AB choice against your own Pilot results, run the following command.

```bash
skepticrl agent-compare --root "$STUDY_ROOT" --backend vllm --suite pilot --freeze AB
```

The comparison directory now contains `frozen-config.json` with the selected arm (`A`, `B` or `AB`), its settings and the configuration and episode hashes for each of the three runs. Use a separate `--out` directory if the choice or evidence changes. Mock and Smoke results cannot be frozen.

## Dev follow-up

The [Dev extension guide](dev-extension.md) covers the same-task rule comparison, the remaining 800 Dev tasks and the pagination control. The default `agent-study` command still runs only the original 366-episode matrix.

## Handoff to Week 3

Keep the chosen Standard instructions, tool definitions, decoding limits and thinking setting fixed for the Base, SFT and GRPO evaluations. The Dev trajectories in this study are diagnostic only. Use [independent training plans](training.md) for the following steps.

1. Generate new examples from Train seeds. Give the teacher only the public observations and use hidden labels after the episode for grading. Replay a small batch before scaling to roughly 2,000 accepted examples.
2. Record correctness, evidence validity, execution cost and reward separately. Require correct decisions with valid evidence and reject trajectories costing more than twice the reference policy on the same task.
3. Aim for comparable numbers of clean, recoverable and unrecoverable cases across budgets and risks. Include cheap direct answers, cursor use within one source, recovery after a discrepancy and justified abstention when recovery fails.
4. After SFT, sample eight trajectories per Dev task in a separate diversity check. Inspect distinct action sequences, within-task reward variation, mixed outcomes and groups with only cost variation before starting GRPO.
