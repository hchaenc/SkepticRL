# SkepticRL release notes

## Unreleased

- Publish the [five-policy ID Test results](docs/id-test.md), [paired intervals](docs/id-test-tables.md), [aggregate data](docs/data/id-test-results.json) and [reproducible figure](docs/images/id_test.png). Paired GRPO gained 126 successes over Full 238, including 10 in deployment. The [CPU audit](scripts/audit_id_test.py) reconciles the extra tool costs and the −0.0028 deployment utility change.

- Add [four-GPU ID evaluation](docs/final-evaluation.md#week-51a-four-gpu-execution). Keep matched triplets and risk histories together, resume each worker on its original GPU and replay all four partitions before computing the paired estimates.

- Freeze the [Week 5.0 ID Test comparison](docs/final-evaluation.md) and add a local [evaluation runner](scripts/evaluate_final.py). Verify the paired GRPO export, rehearse on synthetic inputs, resume individual episodes and risk choices, and replay all five policies offline before reporting.

- Close the [decision-weighted SFT comparison](docs/decision-evaluation.md) on HOLD. At 1% risk, ×10 reduced checks by 21 relative to ordinary continuation and added 45 relative to Full 238 on 349 Dev histories. Publish [aggregate results](docs/data/decision-sft-dev.json), the [figure](docs/images/decision_sft.png) and a [CPU audit](scripts/audit_decision_sft.py). Keep the five original Test policies.

- Verify both Week 4D.2 step-48 adapters and add the [Week 4D.3 evaluation](docs/decision-evaluation.md). Compare original SFT decisions, 349 paired Dev histories and 200 episodes per arm. Replay the archived Full reference on CPU.

- Implement the [Week 4D.1 trainer](docs/decision-sft.md#week-4d1-local-trainer). Audit the two loss masks on the original data, exercise both arms on a tiny CPU model and verify checkpoint recovery.

- Freeze the [Week 4D.0 comparison](docs/decision-sft.md). Two 48-update continuations from Full 238 differ only in the weight on 546 discretionary tool-name tokens. Add CPU plan verification and a conditional sixth Test row.

- Publish the [Full 238 first-decision audit](docs/sft-decision.md), [aggregate results](docs/data/sft-decision-audit.json) and [reproducible figure](docs/images/sft_decision.png). Replay 5,136 inputs and separate original prefix fit, edited risks and held-out histories.

- Close the [paired GRPO pilot](docs/grpo-paired.md#week-4c2-results) on HOLD. Publish the [Train aggregates](docs/data/grpo-paired-audit.json), paired intervals and [figure](docs/images/grpo_paired.png). Add `--mode paired-audit` for offline verification. Retain Full 238 as the primary model and paired step 3 for comparison.

- Implement the [paired GRPO pilot](docs/grpo-paired.md) with risk-weighted losses, independent branch baselines, per-update stops and offline verification. Publish the [512-fixture CPU comparison](docs/data/grpo-paired-cpu.json) and exercise the TRL optimizer on a tiny CPU model.

- Reproduce the [two early stops](docs/grpo-short.md#week-4b4d-results) from sealed Train archives. Compare first-step check preferences and replay fixed routes across hidden worlds. Freeze a [paired pilot](docs/grpo-paired.md) from Full 238 with a three-update limit.

- Prepare [two short GRPO runs](docs/grpo-short.md) from Full with 16 tasks per update. Monitor check preferences and direct submissions at each step, replay early stops and compare only the steps both arms reached.

- Add a [forward-only comparison of Full and Pilot](docs/grpo-pilot.md#week-4b4b--compare-full-and-pilot-on-the-same-histories) with verified adapter switching, paired probability and log odds intervals, and offline report checks.

- Audit the [first GRPO Pilot](docs/grpo-pilot.md#week-4b4a--audit-the-first-pilot) offline. Preserve the original decision, add low-risk and gap alarms for future runs, and track conditional tool preferences on 32 paired Train histories per update.

- Freeze [GRPO behavior checks](docs/grpo-pilot.md#week-4b0--behavior-checks) and Dev targets. Stop on a midpoint regression, verify archived decisions offline, and report reward variation by risk and realized fault.

- Add [single-GPU GRPO smoke and pilot runs](docs/grpo-pilot.md) with a live Full preflight, matched greedy Train controls, gradient and reference checks, and offline verification of exported adapters.

- Add [turn-wise GRPO training on CPU fixtures](docs/grpo-local.md), batched HF sampling, a TRL training step with a frozen LoRA reference and a separate Full adapter preflight. Center rewards within each task, use a fixed token divisor, report advantage magnitudes by source and accumulate eight tasks per update by default.

- Add [HF Dev-200 and three-level risk evaluation](docs/sft-compact.md) with `skepticrl sft-compact`, resumable per-decision archives and offline replay. Test [TRL integration on CPU](docs/grpo-compatibility.md) in a separate environment.

- Add an independent [HF and vLLM behavior check](docs/sft-behavior.md) with `skepticrl sft-behavior`. Separate adapter identity from numerical agreement, replay paired tool use and retain the original Dev proof requirements.
- Add `skepticrl sft-risk` for [paired risk measurements](docs/sft-risk.md). Score four complete tool names alongside greedy decisions, resume by candidate, estimate cost from Smoke and render paired changes and risk curves offline.
- Add `skepticrl sft-audit` to [verify both completed LoRA runs](docs/sft-audit.md), count train-only supervision and reproduce the paired risk intervention with a scripted control. Freeze a separate Weighted SFT review rule in the exploration plan and paired reports.

- Require independent [PEFT and vLLM probability checks](docs/sft-evaluation.md#run-the-paired-evaluation-after-training) for the paired skill and exploration runs. Add [pilot decision rules](docs/sft-exploration.md#frozen-pilot-criteria), a matched deployment control, a three-setting smoke study and per-source advantage counts by risk and fault.
- Add `skepticrl sft-explore` for [eight rollouts per Dev task](docs/sft-exploration.md). Verify and resume individual samples, report evidence and refusals on separate populations, and measure within-task reward and decision variation before GRPO.
- Add `skepticrl sft-eval` to [replay 800 Dev tasks](docs/sft-evaluation.md), separate proof use from refusal recall and verify both final adapters before paired comparison. Publish the unmodified 4B baseline and three scripted controls. Bind fresh Base, Full and Selective runs to one checked vLLM launch and report paired skill intervals with shared backup opportunities.
- Audit [three Qwen3-4B LoRA pilots on one A40](docs/sft-gpu-pilot.md). Select one call per forward pass for the matched runs and publish step-level aggregate metrics.
- Add `skepticrl sft-train` for [Qwen3 LoRA training](docs/sft-training.md), with an offline plan audit, a CPU rehearsal, a GPU pilot and resumable matched runs. Keep training dependencies optional.
- Freeze [matched SFT updates, validation and the E5 interface study](docs/sft-protocol.md) with `skepticrl sft-freeze`. Reserve 100 whole dialogues, pin the evaluation design and replay the adapters on independent synthetic cases.
- Add `skepticrl sft-tokenize` for [offline Qwen3-4B training inputs](docs/sft-tokens.md). Recalculate remaining tokens after every action and verify Full, Selective and Weighted targets.
- Add `skepticrl sft-export` to build and independently replay [2,000 mixed Train demonstrations](docs/sft-corpus.md). Keep dialogues and per-task audit records local.
- Add `skepticrl sft-mix` for [mixed SFT sampling](docs/training.md#mixed-sft-sampling), quota checks and an offline comparison of message weights. Preserve the original pilot export.
- Add `skepticrl sft-pilot` and `--check` to generate and replay [120 Train demonstrations](docs/skill-pilot.md). Report skill coverage, selection effects and both message-level loss masks. Only aggregates ship with the source.
- Compare [Qwen3-4B and five rules](docs/dev-extension.md) on 800 Dev tasks outside prompt selection. The model solved 549 tasks, including 0 of 101 faults in the risk sample.
- Publish the [4B and 32B Pilot comparison](docs/strong-reference.md) and six pagination conditions per model. The direction of backup use changed with model size under matched billing.
- [Audit four scripted teachers](docs/teacher-selection.md) on independent Train tasks. Report how filtering changes evidence collection and which refusal proofs are missing.
- Document the [training and evaluation plan](docs/training.md), including the frozen baseline, future SFT ablation and paired GRPO comparison. The Dev results use the original weights.

## v0.1.0 · Skeptic-Env and Skeptic-Bench v0.1

- Simulate order analytics with silent truncation, stale snapshots, duplicate rows and conflicts. Grade both answers and refusals using receipts and tool budgets.
- Rebuild 5,000 fingerprinted tasks across Train, Dev, Test and OOD. Compare [five reference policies](docs/bench-dev.md) and inspect the [analytical decision boundary](docs/e0.md).
- Run scripted or vLLM agents with resumable checkpoints, trace replay and paired bootstrap intervals. [Qwen3-4B Dev results](docs/qwen3-dev.md) cover 396 Smoke and 300 Pilot episodes.
- Use [AB with Standard](configs/qwen3-4b-ab.json) as the evaluation baseline. It solves 67/100 Pilot tasks yet misses all eight actual faults in the 50-task risk sample.
- Generate independent, replay-checked [SFT and RL task plans](docs/training.md). This release contains scenario generation and evaluation. Teacher demonstrations, fine-tuned weights and GRPO training are planned.

### Reproduction

Use Python 3.11 or later. Follow the [quick start](README.md#try-it-locally) from the source archive. The wheel installs the simulator and CLI. The source archive also includes the locked dependencies, plots, runbooks, tests and aggregate results. Generate task ledgers locally. Model weights, credentials and raw logs stay outside the distribution.
