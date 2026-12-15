# Week 3D.2 and 3D.2.5 · Can the same task elicit different decisions?

The [deterministic comparison](sft-evaluation.md) measures retained skills. This diagnostic asks whether eight fresh starts on the same task can produce alternatives that GRPO could learn from. It uses no additional teacher instructions. A positive result supports considering a small pilot after a skill review. It cannot establish risk sensitivity or measure a training gain.

## Frozen design

Each of Full and Selective uses its final step-238 adapter on the same 800 Dev tasks outside the Pilot. Sample each model 6,400 times, for 12,800 episodes total. The recommended matched design adds 450 deployment tasks on Base for a total of 16,400. Compare arms only on common tasks. Leave Test, OOD, E5 and the RL training set untouched.

| Track | Tasks | Rollouts per model | Role |
|---|---:|---:|---|
| Deployment | 450 | 3,600 | Minimum checks and review |
| Paired | 270 | 2,160 | 90 triplets, each member has its own eight rollouts |
| Observable | 80 | 640 | Separate diagnostic including clean controls |

Keep Standard AB, pagination guidance, clarified tools, thinking off, 512 tokens per turn, 4,096 tokens per episode, 20 calls, repeat limit three, two format retries and cost coefficient 0.5. Fix **temperature 0.7 and top-p 1.0** before collecting any model results. The [shared GRPO rollout protocol](../src/skepticrl/training/grpo_protocol.py) freezes group size, sampling, prompt and budgets for the future training sampler. The primary evaluation keeps temperature zero.

Use root seed 42. For index 0 through 7, take the first eight hexadecimal digits of SHA-256 over the canonical JSON array `["sft-exploration-v1",42,unit,index]`, interpreted as an integer modulo 2³¹. The unit is the triplet ID when present and the task ID otherwise. Check that all eight seeds differ. Reuse the same schedule for both arms and triplet siblings. Restart the environment and chat for each rollout, holding its request seed fixed across turns and transport retries. Neither the private ledger seed nor the task or group ID goes into the prompt. The seed schedule makes the requests reproducible. GPU scheduling can still affect sampled outputs.

## Minimum checks

[Metrics](../src/skepticrl/evaluation/exploration.py) use replayed outcomes and actual evidence. Each row reports a rollout fraction and the number of distinct contributing tasks out of eligible tasks. For example, eight refusals on one task contribute one distinct task. The opportunity counts below come from the frozen Dev cases. No fine-tuned model results are reported here.

| Minimum on deployment | Eligible population per arm | What counts |
|---|---|---|
| High-risk check | 135 tasks at 30–80% risk, 1,080 rollouts | Obtain an independent count, primary timestamp or replica page. Also report attempts and receipt types separately. |
| High-risk valid refusal | 25 unavailable high-risk tasks, 200 rollouts | Grader accepts the refusal and its evidence. A refusal alone is insufficient. |
| Low-risk direct answer | 180 tasks at 1–5% risk, 1,440 rollouts | Correct answer with a valid computation. The first move beyond primary reads and merges is compute, with no count, metadata or replica call anywhere. Also count all submissions without checks. |
| Mixed results | 450 groups of eight | At least one success and one failure within the same task. |
| Alternative routes | 450 groups of eight | Different nonempty ordered calls including arguments lead to success and failure with reward variation. Exclude terminal format errors and budget stops involving format errors from this route check. |

Every minimum must occur at least once. A high-risk refusal may also supply a high-risk check. The two rates answer different questions. Report **any refusal on an answerable task** separately over 419 tasks, 3,352 rollouts. The other tracks never fill deployment gaps. A missing denominator gives a null rate.

The report shows the following diagnostics alongside the minimum checks.

- Count distinct tool-name sequences and distinct ordered calls including arguments within each task. Ignore format errors, message IDs and timing. A wrong final value alone can produce a new argument path. Inspect `direct_and_checked` for the share of tasks with both an unchecked submission and a rollout that obtained evidence.
- Compute reward range and population standard deviation within each group, then average over tasks. Report successful groups with the same outcome and reward differences from tool cost separately from variable all-failure groups. Inspect format errors, truncations and success on error-free rollouts.
- For each group, center rewards and divide by the population standard deviation. Use zero when that deviation is at most 10⁻¹². Count absolute values above 10⁻¹² over **all** rollouts, including constant groups. This is a diagnostic estimate of available signal. No optimizer runs.

## Frozen pilot criteria

A missing minimum yields `blocked`. If the minimum checks hold, use these predeclared engineering criteria to decide whether to run a small pilot. They have no claim to statistical significance or optimality.

| Deployment measure | Rule on distinct tasks |
|---|---:|
| High risk with both an unchecked submission and a receipt-bearing rollout | ≥14/135 |
| High-risk faults with at least one checked success and one direct failure | ≥8/75 |
| High-risk unavailable tasks with a valid refusal | ≥3/25 |
| Low-risk tasks with a correct direct computation | ≥18/180 |
| Tasks with both success and failure | ≥45/450 |
| Cost-only tasks among tasks with reward variation | ≤70% |

With all minima present, any missed criterion, missing denominator or unexpected frozen population triggers `review_required`. Exactly 70% meets the cost criterion. Meeting all criteria yields `ready_for_grpo_pilot`, subject to reviewing [3D.1 retention](sft-evaluation.md), false refusals and budget. This recommendation covers only a pilot. Smoke, scripted fixtures and Base have `diagnostic_only` status and null decisions. The plan prints hashes of both the sampling settings and the decision rules before any model responses.

### Interpreting the signal

Classify each deployment task's eight rewards as constant, mixed success and failure, successful with only cost differences, or all failed with varying rewards. For each source report task counts, nonzero advantages among its rollouts and its share of all nonzero advantages in that stratum. Standardization can give a small cost difference considerable weight. Counts alone do not measure gradient magnitude.

Break down the results by risk (1–5%, 7.5–20%, 30–80%) and realized clean or faulty state. The high-risk sample contains 60 clean tasks, 50 recoverable faults and 25 unrecoverable faults. Hidden fault labels enter analysis only after sampling.

- `direct_and_checked` counts tasks with both routes. A direct submission attempted no count, metadata or replica call. A checked rollout received evidence. A failed check attempt that yielded no evidence belongs to neither route.
- `checked_reward_advantage` counts tasks with a positive mean reward gap among tasks with both routes. Average each route within task first. A gap must exceed 10⁻¹². Also report the mean of the task gaps.
- `verification_rescue_rate` counts tasks with a checked success and a failed direct submission over **all faulty tasks** in that stratum, including faults on which only one route appeared. This comparison is descriptive. Routes can also differ in pagination and computation.

## Weighted SFT review

`--plan` also prints a separately hashed [Weighted 0.2 rule](sft-audit.md#weighted-fallback). Verified paired runs add `weighted_fallback` to the JSON and report high-risk coverage, fault coverage and rescues side by side. If either arm meets both core thresholds, keep the primary comparison. When the pair falls short, first check whether an arm saw both routes on at least eight high-risk faults but rescued fewer than eight. That outcome warrants an execution review. Only a remaining shortage of route coverage in both arms leads to `review_weighted`. The original pilot gates, sample archive and seed schedule stay unchanged.

Use the [paired risk intervention](sft-audit.md#paired-risk-intervention) to isolate the effect of the published risk on a single next decision. The [greedy and continuous risk measurements](sft-risk.md) use forced histories that never enter exploration metrics.

## Rehearse locally

Run from the repository root. Planning can prepare missing Dev files and makes no model requests. It works before the adapters exist.

```bash
skepticrl sft-explore --backend vllm --profile remaining --arm matched --plan
skepticrl sft-explore --backend vllm --smoke-study --plan
skepticrl sft-explore --collect
skepticrl sft-explore
```

The last two commands collect and replay 22 smoke tasks with scripted Direct and Verify policies under the same Standard messages. Add `--profile remaining` to both for a 6,400-episode CPU rehearsal. These results only validate the pipeline.

## Smoke study on one verified server

Complete the [3D.1 reference, runtime check and preflight](sft-evaluation.md#run-the-paired-evaluation-after-training) after training. Reuse its local `TRAIN`, `LAUNCH`, `PROOF` and `URL` variables. Both collection and offline replay verify the probe scores and launch. Only collection requires the live endpoint.

The study runs all three models with identical tasks and seeds. It takes **1,584 episodes** in total. Use this in place of the separate single-setting smoke if running the study.

| Cell | Temperature | Workers | Rollouts | Use |
|---|---:|---:|---:|---|
| serial | 0.7 | 1 | 528 | Throughput control |
| primary4 | 0.7 | 4 | 528 | Main sampling setting |
| sensitivity | 1.0 | 4 | 528 | Temperature sensitivity only |

For whole-device memory, start the optional sampler on the **GPU host** in another terminal before the study. Use the physical device ID reported by `nvidia-smi`. Keep client and host clocks synchronized.

```bash
python scripts/sample_sft_gpu.py --launch /workspace/launch.json --device 0 --out /workspace/gpu.jsonl
```

Run the following on the **local client**. Optionally append `--hourly-usd` with the current total hourly rate from the Pod.

```bash
skepticrl sft-explore --backend vllm --smoke-study --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" --base-url "$URL" --collect
```

Stop just the sampler with Ctrl+C and copy its log to the client. Recompute the study offline, omitting `--gpu-log` if unavailable.

```bash
skepticrl sft-explore --backend vllm --smoke-study --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" --gpu-log artifacts/3d1/gpu.jsonl
```

`smoke-study.md` compares episodes/hour, output and total tokens/second, failed attempts and timeouts including retries, sampled memory peaks, speedup and sensitivity. Per-cell reports contain the full diagnostics. GPU samples arrive roughly every second. The peak includes other processes and may miss brief spikes. Missing coverage or gaps over five seconds yield null. A resumed arm retains quality measurements and shows final-session attempt counts, with speed and memory omitted.

Projections multiply each arm's measured seconds per episode by the planned episode count. A projection requires valid timings for all three arms at that concurrency. The task mix, fixed execution order, cache warmup and accelerator scheduling can affect throughput. Projections exclude setup, pauses and downtime. The 10 deployment smoke tasks include no high-risk unavailable cases. Check failures, memory headroom and throughput before using four concurrent tasks. Temperature 1.0 stays exploratory regardless of scores.

## Formal collection

On the local client, keep the verified vLLM process and SSH tunnel open.

```bash
skepticrl sft-explore --backend vllm --profile remaining --arm matched --workers 4 --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF" --base-url "$URL" --collect
```

| Arm option | Tasks per arm | Total rollouts |
|---|---|---:|
| `matched` | 450 Base deployment, 800 Full and 800 Selective | 16,400 |
| `base-deployment` | 450 Base deployment only | 3,600 |
| `both` (default) | 800 Full and 800 Selective | 12,800 |
| `all` | 800 for each of three models | 19,200 |
| `base`, `full` or `selective` | 800 on the named arm | 6,400 |

Four client workers are the default for vLLM exploration. Workers run independent tasks within one arm, with each task's eight samples processed in order. Keep the same workers and endpoint throughout collection. Run only one client per arm and experiment at a time. Use one worker if the smoke study shows instability. The separate deterministic 3D.1 comparison retains one worker.

Each completed rollout is replayed and saved atomically. A network interruption leaves the unfinished slot pending. Repeat the command against the same live launch. Different service launches, temperature controls and Base subsets have separate archives. A verified `both` run and a `base-deployment` run can be combined with `--arm matched` on the same launch without resampling.

## Replay offline

Keep the original adapters, local training exports, launch and proof. Omit `--collect` and the URL to verify completed archives and regenerate both reports without a server.

```bash
skepticrl sft-explore --backend vllm --profile remaining --arm matched --checkpoints "$TRAIN" --launch "$LAUNCH" --proof "$PROOF"
```

- **Private** files under `artifacts/bench/exploration/` include the launch record, configuration, compressed per-rollout checkpoints and completion manifest. Every checkpoint binds its configuration, task, slot, seed and trace. An incompatible setting, missing sample in a completed matrix or damaged checkpoint stops the run. Replay checks observations and grades against the frozen environment.
- **Aggregates** under `artifacts/bench/comparisons/<backend>/sft-explore/<profile>/<launch>/<arms>/` include `exploration.json` and `exploration.md`. Use `--out` to choose a different destination. Keep private references, proof, logs and raw trajectories out of Git. Only share reviewed aggregates.
