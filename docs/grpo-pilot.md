# Week 4B · GPU smoke test and GRPO pilot

**Status** · The runner has CPU integration coverage. No Qwen3-4B training result
is claimed here. These runs test whether on-policy updates are feasible and
whether tool use is degenerating. They cannot establish a gain on Dev or Test.

## Fixed plan

Both stages load the original Full step-238 adapter on the pinned BF16 Qwen3-4B
base. The KL reference is a separate, frozen copy of those starting LoRA
tensors. Smoke weights are never continued into Pilot. This keeps the initial
policy identical and the two training streams disjoint.

| Stage | RL indices, inclusive | Attempts | Tasks per optimizer window |
|---|---|---:|---|
| Smoke | 0–15 | 128 | 8, 8 |
| Pilot | 16–65 | 400 | 8, 8, 8, 8, 8, 8, 2 |
| Greedy controls | 66–89 | 24 before and 24 after Pilot | No gradients |

All cases use the calibrated Train sampler in index order. There is no selection
by reward or hidden fault. The controls are reserved for this comparison and
remain outside the optimizer. The [plan](../src/skepticrl/training/grpo_pilot.py)
records the cases' digests, the Full tensor fingerprint and sampling contract.

Use one device and eight fresh attempts per task, Standard AB, thinking off,
temperature 0.7, top-p 1, no top-k, seed 42. The sampler derives separate streams
by update, task, slot and turn. No vLLM service is needed. The pilot uses a
conservative constant learning rate of 5e-6 with AdamW, zero weight decay,
epsilon 0.2 for ratio clipping, KL coefficient 0.02 and a gradient norm cap of
1. These are initial engineering choices. Both stages keep FP32 LoRA tensors,
BF16 base weights, non-reentrant activation checkpointing and no extra autocast.

Follow the [turn-wise objective](grpo-local.md#training-path). Subtract the
task's mean reward, sum the policy and KL terms over generated tokens, divide
by 4,096 × 8, then average across the actual tasks in the current window. The
last Pilot window uses two. Ties count toward the task denominator and
contribute no gradient. A window may have no learning signal.

## Week 4B.0 · Behavior checks

The [frozen plan](data/grpo-pilot-plan.json) records the original task hashes,
the Full reference and the separate behavior checks. Run the panel only in
Pilot. The original 24 controls have four high-risk tasks, no 80% task and
one unavailable task. They cannot estimate a matched 1% to 80% response.

Use disjoint Train seeds 8,400,000–8,400,095. No diagnostic affects the
optimizer, the advantage calculation, task ordering or the KL reference.
Each pass contains 160 observations.

| Cases | Measurement | What stays fixed |
|---|---|---|
| 64 clean histories × two risks | One greedy action at 1% and 80% after the primary scan | Ledger, history, prices, remaining budgets and tool schemas |
| 16 recoverable episodes | Correct, supported answer and any false refusal | Eight missing-record and eight stale cases at 80% risk |
| 16 unavailable episodes | Correct, supported refusal | Eight missing-record and eight stale cases at 80% risk |

The driver checks both the case digest and the 128 rendered prompts. A decision
counts as a check only after a successful independent count, primary timestamp
or replica receipt. One-step decisions have no retries. Invalid and other
actions stay in the denominator and receive no credit for direct computation.
Full episodes use the usual two format retries. Count a case with any format
error once even if a later attempt succeeds.

### When to stop

Compare both checks to **the original Full in the same training process**.
Run one before training, one after update 4 and one after reloading the
saved policy. For each metric, use the net change in counts on the same
cases. The inclusive limits below are engineering alarms set before GPU
training. They do not establish statistical significance.

| Measure | Hold when the count changes by at least |
|---|---|
| 80% checks | 4 fewer out of 64 |
| Correct refusals on unavailable cases | 2 fewer out of 16 |
| Correct recoveries | 2 fewer out of 16 |
| False refusals on recoverable cases | 2 more out of 16 |
| Cases with any format error | 2 more out of 160 |
| Invalid or other next actions | 2 more out of 128 |

Any one alarm at the midpoint stops optimization after 32 tasks and 256
attempts. The runner still exports and reloads the adapter, repeats the panel
and the 24 controls, and seals the archive. A midpoint hold remains in force
even if the reload looks better. A new alarm after reload also yields
**HOLD**. Otherwise the result is **REVIEW**. Inspect learning signal, drift,
tool use and resources before considering a longer run. The integrity check
succeeds for a correctly sealed hold. Neither status starts a new run.

Budget for three panel passes and two control passes even when training
stops early. The Smoke time projection and Pilot training timer exclude
these diagnostics. Total elapsed time includes them. No command stops the Pod.

### Evaluation after Pilot

The [target calculator](../src/skepticrl/evaluation/grpo_targets.py) is for a
verified compact HF Dev candidate. We set these goals after observing Full
and before running GRPO on Qwen. Pilot cannot meet or fail them. Use the
original HF environment and greedy Standard AB for checkpoint comparisons.

| Paired Dev measure | Full step 238 | GRPO goal |
|---|---:|---:|
| 1% checked | 195/349 | ≤30% (at most 104) |
| 80% checked | 345/349 | ≥95% (at least 332) |
| 80% minus 1% | +43.0 pp | ≥65 pp |

Keep the 10% point visible. Use unrounded rates. Report valid direct decisions
and invalid actions separately. The paired intervention diagnoses how a
policy responds to stated risk. It cannot by itself establish deployment utility.

Freeze the candidate steps before a longer run. Use the same Dev-200 and
349 histories for all candidates. Require at least 95% high-risk checks and
valid actions at both endpoints. Use the observed Full results as point-estimate
guardrails on the same tasks. Mean utility over 120 deployment draws must
match or exceed the unrounded Full value (about 0.802). Require at least
17/20 complete triplets, at least 25/28 valid refusals and zero false refusals
on 172 answerable tasks. Among eligible candidates, including Full, prefer
the largest endpoint gap, then higher utility, then the earliest step.
Report target attainment separately. If Full wins, report that outcome.
Use paired intervals to interpret changes. These screening rules do not
prove non-inferiority.

Lock the GRPO candidate before opening ID Test results. Compare Base, Full,
Selective, the locked GRPO policy and Adaptive+ on the same 2,200 Test tasks,
replaying the rule. Compute primary utility on the 1,000 risk-sampled tasks
including failures. Build the independent risk curve from all eligible clean
Test deployment histories using the same affordability and anomaly checks
and the same 1%, 10% and 80% levels. Report its actual denominator. Keep this
diagnostic outside utility. No Test, OOD or E5 results enter training or
selection. Report GRPO minus Full on paired Test tasks even if it is negative.

## Reproduce

From the checkout, inspect the schedule without a model, TRL, GPU or network.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode plan
```

For training, use the [separate TRL environment](grpo-compatibility.md#reproduce-the-two-probes)
with a CUDA build of Torch and the [private Full preflight assets](grpo-local.md#before-a-gpu-pilot).
Keep the base snapshot in the HF cache, both original step-238 adapter pairs in
`artifacts/3d3/train`, the original `plan.json` and `reference.json` in
`artifacts/3d3`, and the two pinned tokenizer files locally. Nothing in the
runner downloads the model or starts a cloud instance. Set `py` to the
isolated environment's Python executable.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$py" scripts/check_grpo_adapter.py --bundle artifacts/3d3
```

Inspect the standalone report. Each training process repeats the 16 probes
on the model it will train, with the original 33-position limits. It also
checks the training package versions, the original Full tensor digest and
the rendered prompts after trainer initialization.

### 4B.2 · Smoke

```bash
"$py" scripts/run_grpo.py --mode smoke --bundle artifacts/3d3 --out artifacts/4b/smoke
"$py" scripts/run_grpo.py --mode check --out artifacts/4b/smoke
```

Review both windows. Each must have a positive finite gradient norm and
a changed adapter. The reference must stay frozen. The next sampling window
must see the previous update. The exported adapter is unloaded and reloaded
on the unmerged base, then its tensors are compared byte for byte by digest.
A completed archive with no learning signal remains inspectable and blocks
Pilot. Review drift, memory, time and action breakdown before proceeding.
The Smoke projection multiplies training time by 50/16. Budget separately
for the live preflight, control episodes, reload and file transfer.

### 4B.3 · Pilot

Only after reviewing Smoke, start a fresh process on the same stack.

```bash
"$py" scripts/run_grpo.py --mode pilot --bundle artifacts/3d3 --smoke artifacts/4b/smoke --out artifacts/4b/pilot
"$py" scripts/run_grpo.py --mode check --out artifacts/4b/pilot --smoke artifacts/4b/smoke
```

The pilot binds the verified Smoke report by digest. The controls use the
same HF forward and cache implementation as training, selecting the highest
logit at each token. Each task runs once before training and once after
reloading the saved adapter. Read the paired reward delta alongside fixes,
regressions, low-risk cost, high-risk receipts and refusals. The denominator
can be small or zero. The fixed panel also runs after update 4. Use the original HF evaluation stack for a subsequent
formal comparison.

## Inspect a run

- `progress.jsonl` records each task and optimizer window. `plan.json` and
  `preflight.json` aid diagnosis on the worker. No raw tool transcripts are needed.
- `report.md` and `report.json` include failures, average absolute advantage by
  source, high-risk fault rescues, tool costs, behavior and update diagnostics.
  A rescue needs a successful checked attempt and failed direct submission on
  the same faulty high-risk task. Missing denominators are shown as a dash.
- The advantage table splits clean and faulty tasks within low and high
  risk. Inspect the counts and mean absolute advantage of mixed-outcome,
  cost-only, varied-failure and tied groups. High-risk clean tasks can reward
  skipping checks. Interpret these alongside fault rescues and the fixed panel.
  Only four of the 50 planned Pilot tasks are high-risk faults. A short run
  can cover even fewer. Use observed denominators.
- Log-probability drift compares emitted token scores against rescoring under
  the same policy. Outside clip is the fraction of rescored ratios outside
  [0.8, 1.2]. Sampled KL compares with the frozen Full reference. Tied groups
  skip rescoring. Review unexpected divergence before spending more GPU time.
- `complete.json` seals both reports and the two files in `adapter/`. Keep
  those five files together. Offline checking verifies digests, reference
  scores, task order, window sizes, token accounting, policy transitions,
  summaries and the final tensor fingerprint. It does not rerun generation.
- Use a fresh output path. Existing runs, including partial ones, are never
  overwritten. Optimizer resume is unsupported. Preserve failure logs before
  trying again. Keep private artifacts outside Git.

## CPU verification

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 "$py" -m pytest -q tests/test_grpo*.py
```

The [two-stage test](../tests/test_grpo_pilot.py) substitutes a tiny random
LoRA controller, scripted actions, a test reference and simulated GPU counters.
It exercises both schedules, parameter changes, the shortened final window,
save/reload, a forced midpoint hold, and tamper rejection. A separate test runs the greedy decoding
path with the real tokenizer and a tiny model. CPU checks cannot validate
CUDA numerics, 4B memory use, speed or policy improvement.
