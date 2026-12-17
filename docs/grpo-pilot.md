# Week 4B · GPU smoke test and GRPO pilot

**Status** · Qwen3-4B completed Smoke and a seven-update Pilot on one RTX 5090.
The [Train audit](#week-4b4a--audit-the-first-pilot) found a sharp increase
in low-risk greedy checks by update four. Keep Full step 238 as the starting
point. There is no measured GRPO gain on Dev or Test. Both [short runs](grpo-short.md#week-4b4d-results) stopped early under their own protocol.
The [next pilot](grpo-paired.md) will pair hidden worlds for each task.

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

The [original plan](data/grpo-pilot-plan-v1.json) records the original task hashes,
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
cases. These inclusive limits are engineering alarms. Six were frozen before
training. The two marked v2 were added after inspecting the first Pilot.
The [current plan](data/grpo-pilot-plan.json) preserves the original sample
order, optimizer settings and Dev criteria.

| Measure | Hold when the count changes by at least |
|---|---|
| 80% checks | 4 fewer out of 64 |
| 1% checks (v2) | 4 more out of 64 |
| 80% checks minus 1% checks (v2) | Net gap shrinks by 4 out of 64 |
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

Budget for three panel passes, per-step probes and two control passes even when training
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

## Week 4B.4A · Audit the first Pilot

The [aggregate](data/grpo-pilot-audit.json) comes from the sealed Pilot and
its prerequisite Smoke. Rerun locally with the matching private archives.

```bash
PYTHONPATH=src python scripts/run_grpo.py --mode audit --out artifacts/4b/pilot --smoke artifacts/4b/smoke
```

The command checks both archives under their original protocols and writes
only aggregate JSON to stdout. The original monitor returned **REVIEW**.
Applying the new rules retrospectively would have produced **HOLD** at
update 4. The original training actually completed seven updates.

| Train reading | Before | Update 4 | Reload after 7 |
|---|---:|---:|---:|
| 1% greedy checks | 30/64 | 64/64 | 64/64 |
| 80% greedy checks | 62/64 | 64/64 | 64/64 |
| High minus low | +50 pp | 0 pp | 0 pp |
| Recovered | 16/16 | 16/16 | 16/16 |
| Valid refusal | 16/16 | 16/16 | 16/16 |

Both later readings chose `count_orders` for all 128 decisions. The original run recorded
no continuous scores. A later forward pass measured only the two endpoints. A small change
near a tie can flip a greedy decision. The last sampled KL (0.00136) averages
rescored tokens collected **before** update 7. It cannot bound the final
change at a particular tool choice.

All seven updates changed the adapter. Of 400 rollouts, 388 succeeded and
303 obtained independent evidence. There were 53 ratios outside the clip
range over 118,782 rescored tokens. Training took 3,966 s, excluding panel
checks, control episodes and setup. The 24 greedy controls remained 24/24
correct. Nine clean cases added checks, spending 57 extra cost units and
lowering the mean reward by 0.04345 across all 24. Six were at 2–3% risk,
one at 7.5% and two at 10%. Only the six fall in the low band. They account
for 46 extra units and 74.3% of gross reward losses.

### What the reward supports

For those nine switches, direct and count-first scripts match both observed
clean costs and grades. Force each of the four fault types in the simulator
using the same case options. Use the grader's actual costs, the task's
recoverability and equal weights for stale and missing data. Assume the
script follows a mismatch through replica recovery or supported refusal.
A forced fault can change the underlying ledger. These are scripted
counterfactuals for selected cases, with no estimate of model reliability.

The average clean penalty L was 0.11586 and the average gain on faults G was
1.49089. At a shared risk p the expected difference is pG − (1 − p)L.
The crossing L/(L + G) is **7.21%**. Individual thresholds range from
2.41% to 11.73% with a median of 6.74%. With each case's own risk and
prices, checking wins on 2/9. This calculation cannot set a universal
routing threshold or establish deployment utility.

Applying the same two scripts to all 50 training cases favors direct on all
six 1% cases. Count-first wins on all seven mixed-outcome cases. These include
the 10% and 20% cases in the first two updates. A useful check on a faulty
case can coexist with overchecking elsewhere. The scripts cannot tell us
how much any individual update shifted the policy.

### What a larger batch could change

Seven groups mixed successes and failures, 35 varied only in cost and
eight were tied. Mean absolute centered rewards were 0.499 and 0.0406 in
the first two categories. Mixed groups contributed 71.1% of total absolute
advantage, including 66.8% over the first four windows. Each of those
windows already included low-risk cases. Three covered all three bands.
Pooling their recorded magnitudes in adjacent pairs yields mixed shares
of 67.7% and 65.0%. Those rollouts came from different policies. This
arithmetic reveals neither gradient alignment nor the effect of retraining.

Test window size separately from risk stratification. A 16-task window
at fixed task count halves the update frequency for complete windows.
At a fixed number of updates it doubles the task budget. Report both counts.
The Pilot command retains the original 8-task schedule. The [short-run
command](grpo-short.md) freezes two 16-task schedules.

### Continuous checks for the next run

Monitor v2 scores the first 32 fixed Train pairs before training, at every
optimizer boundary and after reload. One forward per history and risk
scores the four full tool names given the same call prefix, at temperature
1 with no sampling. For each input divide the summed mass of `count_orders`,
`query_replica` and `get_metadata` by the mass of all four names including
`compute`. Report mean conditional probabilities, paired high-minus-low
differences, log odds and coverage mass. The rollout temperature remains
0.7. These conditional probabilities and realized evidence receipts answer
different questions. There is no probability-based stopping threshold.

The private report binds scores to the exact policy at each observed step.
Verification checks prompt and token fingerprints in the collection plan,
case order, policy hashes and derived results. Missing phases fail verification.
Smoke and the original v1 Pilot have no such scores. The v2 greedy alarms
still act at the midpoint and after reload.

## Week 4B.4B · Compare Full and Pilot on the same histories

The [endpoint plan](data/grpo-endpoint-plan.json) fixes the first 32 pairs
from the original Train panel. The original greedy decisions on these
histories were already known. New forward passes on the two archived policies
found that **84.8% of the high-minus-low gap in mean log odds remained**.
The midpoint of the two mean log odds moved up by 1.750. The smaller
probability gap reflects the nonlinear scale near probability one.

| Policy | Conditional check at 1% | Conditional check at 80% | Mean log odds gap [95% CI] |
|---|---:|---:|---:|
| Full 238 | 46.92% | 66.61% | 0.839 [0.753, 0.925] |
| Pilot 7 | 83.82% | 91.03% | 0.711 [0.632, 0.788] |

The paired gap change was −0.127 [−0.222, −0.029]. These measurements describe
32 Train histories and one training run. They motivated the [per-step
checks](grpo-short.md#when-to-stop) for future short runs.

| Archived policy | 1% checked | 80% checked | Greedy gap |
|---|---:|---:|---:|
| Full 238 | 15/32 | 31/32 | +50 pp |
| Pilot 7 after reload | 32/32 | 32/32 | 0 pp |

The comparison reads the sealed original Smoke and Pilot, authenticates the
Pilot report and adapter configuration, and checks the live Full policy
against the 16 original probes. It scores Full, unloads the unmerged adapter,
then attaches Pilot 7 to the same pinned BF16 base. Each measurement verifies
the active FP32 LoRA tensors before and after scoring. Both arms share the
same tokenizer, device, template and prompt fingerprints. There is no
generation, training, checkpoint selection or access to Dev or Test.

Use the paths of the original private archives. Run plan or check on a CPU.
Use the [pinned training runtime](grpo-local.md#before-a-gpu-pilot) and one
BF16 CUDA device for run. Keep the base snapshot and the original SFT bundle
available offline. The output directory must be fresh.

```bash
export PYTHONPATH=src USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
args=(--pilot artifacts/4b/pilot --smoke artifacts/4b/smoke)
"$py" scripts/compare_grpo.py --mode plan "${args[@]}"
"$py" scripts/compare_grpo.py --mode run "${args[@]}" --bundle artifacts/3d3 --out artifacts/4b/endpoints
"$py" scripts/compare_grpo.py --mode check "${args[@]}" --out artifacts/4b/endpoints
```

Keep report.json, report.md and complete.json together. The JSON contains
private per-history scores. Offline checking validates the original archives,
recomputes both sets of estimates and intervals, and compares the rendered
report. It cannot independently reproduce a GPU forward pass.

### Read the comparison

- Check the four-name probability mass first. Low mass limits how broadly
  the conditional preferences apply to unforced generation.
- Read the 1% and 80% changes as Pilot minus Full. Inspect the **remaining
  Pilot gap** as well as its change from Full. A higher low-risk score can
  coexist with a positive high-minus-low gap, even when greedy actions agree.
- Inspect the log odds contrast for saturation near probability one. A small
  probability gap alone does not demonstrate that the risk signal vanished.
- The 17 low-risk histories that changed from computation to a check are a
  descriptive subset selected by their observed behavior. Their initial
  median absolute log odds measures proximity to a tie between compute and
  the combined check names. It cannot identify the margin of a greedy token.
- Resample histories 1,000 times with seed 42, keeping both risks and both
  policies paired. The 95% intervals describe variation across these histories
  conditional on a single training run. An interval spanning zero does not
  establish equivalence. No numerical pass threshold or next training run
  depends automatically on this report.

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
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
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
