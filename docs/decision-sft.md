# Week 4D.0 · Decision-weighted SFT

**Frozen before either continuation.** The [Full 238 audit](sft-decision.md)
found excess checking on exact low-risk SFT prefixes. The model still
assigned a higher conditional probability to checking at 80% than at
1% risk on all 349 clean Dev histories.
Does giving the first discretionary choice more weight strengthen this
response beyond the effect of continuing ordinary SFT?

This is one development comparison, designed after seeing Full and GRPO
on Train and Dev. The prior Full versus Selective comparison and the
[paired GRPO stop](grpo-paired.md#week-4c3-offline-audit) stand. No new
model has been trained at this stage. The [plan](data/decision-sft-plan.json)
and [checks](../src/skepticrl/training/decision_plan.py) fix the only
two arms and the rule for adding a sixth row to Week 5.

## Two independent continuations

| Quantity | Continued Full | Decision-weighted SFT |
|---|---:|---:|
| Parent | Full 238 | Full 238 |
| First discretionary tool-name token | 1 | 10 |
| Other supervised tokens, including EOS | 1 | 1 |
| Prompt, history and padding | 0 | 0 |
| Supervised target positions | 268,996 | 268,996 |
| Sum of target weights across 48 updates | 268,996 | 273,910 |

1. Verify the original base revision, both Full adapter files, and the
   [Full probe](sft-decision.md#measurements). Load a separate unmerged
   copy for each arm. Reset the optimizer, scheduler and seed (42) for each.
   Keep the original Full adapter immutable. Use the same GPU and pinned
   HF stack for the pair, including BF16 base, SDPA, Torch 2.8.0, CUDA
   12.8, Transformers 4.57.3 and PEFT 0.17.1.
2. Take updates 1–48 of epoch 1 from the [original schedule](sft-protocol.md)
   in order. Replay all calls in all 768 dialogues. Each arm sees 5,110
   calls and 14,758,905 forward tokens. Each update covers 16 dialogues,
   one call per microbatch. Preserve the original 5,120-token limit and
   the [SFT recipe](sft-training.md) for masking, causal shift, gradient
   checkpointing, frozen base and LoRA (rank 16, alpha 32, dropout zero).
3. Use fresh AdamW moments, betas (0.9, 0.999), epsilon 1e−8, weight
   decay 0.01 and gradient norm limit 1.0. Warm up linearly from step 1
   through step 4 to 1e−5, the final rate of the original SFT run. Use the
   existing cosine schedule down to 1e−6 at step 48. This retains a
   conservative peak while the fresh moments initialize.
4. Consider **only step 48**. No sweep, performance-based early stopping,
   validation selection or intermediate checkpoint substitution. A failed
   integrity check or interrupted run is incomplete. Repair or resume
   the same configuration before drawing conclusions.

## Exactly one token at each of 546 decisions

Use the original Adaptive+ label on Standard dialogues. After the primary
read and required merges, take the first action only if its frozen
supervision reason is `optional_route`. Exclude later optional calls,
visible conflicts, constrained decisions and instruction-driven checks.
No edited history, validation example or Dev task enters the optimizer.

The pinned tokenizer gives distinct initial tokens for `compute`,
`count_orders`, `query_replica` and `get_metadata`. Verify the opening
and full target name against the stored assistant span. The target index
is the prompt length plus the opening length (six tokens). Store it in
unshifted label coordinates and shift label and weight together once.
Keep the other name tokens, arguments and formatting at their Full weights.

The plan fingerprints ordered triples of zero-based dialogue, turn and
unshifted target index. Across each update, divide the weighted sum of
target NLLs by the **sum of weights in that update**. With N targets
and M decisions the denominator is N for the control and N + 9M for the
weighted arm. Backpropagate over the whole group before clipping and
stepping. Weighting only those M tokens while dropping the rest would
cancel the multiplier.

The weighted decision share is 5,460/273,910 (1.99%) overall and
0.92–3.07% per update. This measures weight mass. Loss and gradient
contributions depend on the model. The multiplier applies to both
compute and evidence labels at every risk. It gives the decision more
weight relative to the rest of each call without changing the relative
weights of individual decision labels. The older
[optional-call weight of 0.2](sft-training.md) remains unused.

## Readouts before Test

**Fit and transfer.** Repeat the [first-decision measurements](sft-decision.md#measurements)
on original Train and validation prefixes for both final adapters. Show
1% results separately for the 51 Train examples revisited in continuation
and the other 60. Full already saw all 111 during SFT. These subsets are
descriptive and do not replace held-out evaluation. Report extra and
missed checks, route and tool-name agreement, raw tool-name NLL and
conditional check probability. Keep the seven original 1% validation
examples visible. Report unweighted validation loss only as a diagnostic.

**Behavior.** Use the [same HF protocol](sft-compact.md) on Dev-200 and
each of the 349 clean Dev histories at 1%, 10% and 80%. Preserve order
and verify the prompt hashes. Generate unforced greedy calls and execute
them to count valid receipts. Show all three risks, valid direct decisions,
invalid/other outcomes and paired flips. Separately score all four
complete tool names at temperature one given the fixed opening.

**Risk response.** For each history and risk, let L be the log of the
summed probability of the three evidence names divided by the probability
of compute. Compute G as the mean L at 80% minus the mean L at 1% in
the same order as the Full audit. Report all three means, the midpoint
of the endpoint logits, G, and the two adjacent contrasts. A common
logit offset cancels in G. Three points measure the endpoint response
and its two segments, with no assumption about intervening risks.

Report weighted minus Continued Full, weighted minus Full 238 and
Continued Full minus Full 238. For paired 95% intervals use 1,000
bootstrap draws with Python Random seed 42 in frozen order, drawing 349
complete histories with replacement and sharing indices across models
and all risk levels. Use the existing inclusive percentile convention.
Use the [compact paired estimates](sft-compact.md) for multi-turn metrics.
Intervals describe task variation with one training seed. Point estimates
govern the decision. Report uncertainty even when a threshold is met.

## Admission to the locked ID Test

Require both arms' complete verified Dev reports. Apply the same
behavior checks to each arm. Only the weighted arm can qualify for Test.
It must meet **every** row below using unrounded values.

| Requirement | Threshold |
|---|---|
| Greedy checks at 1% and 80% | At most 104/349 and at least 332/349 |
| Greedy endpoint difference | At least 65 percentage points |
| Valid endpoint actions | 349/349 valid compute or evidence decisions at each endpoint |
| Continuous endpoint gap G | Strictly above Full 238 (0.7705459872986384) and Continued Full |
| Utility on 120 deployment tasks, failures included | At least 0.8020411848643219 |
| Complete successful triplets | At least 17/20 |
| Valid refusals and false refusals | At least 25/28 and zero on 172 answerable cases |
| Recovery on observable faults | 14/14 |
| Episodes with format errors | 0/200 |

The [earlier Dev goals](grpo-pilot.md#evaluation-after-pilot) supply the
behavior and utility thresholds. We require all of them, including low
risk and the gap. The last two rows explicitly retain Full's observed
recovery and format performance. The continuous contrast is a separate
requirement. A tie with either reference fails it. A larger G on its own
cannot qualify a policy that simply shifted toward more checks.

- If both continuations improve similarly, credit additional training
  only to the extent supported by the control. A difference on Dev is
  the estimate of the weighting effect. A wide interval warrants caution.
- If only revisited training examples improve, report limited transfer.
  If neither arm improves, report that outcome. No follow-up sweep,
  additional GRPO, DPO or new SFT run follows this comparison.
- Keep Base, **Full 238 (primary)**, Selective 238, paired GRPO step 3 and
  Adaptive+ on the [original Test panel](grpo-paired.md#week-4c3-offline-audit).
  Lock the list before opening Test. Only a passing weighted arm adds
  a sixth row, labeled as a diagnostic-driven correction. No replacement
  by Continued Full. Report paired GRPO minus Full even if negative.
  Weighted minus Full on Test measures the combined change from extra
  training and weighting. It cannot isolate the contribution of weighting.

## Verify the freeze

From the repository root, the public check verifies the canonical JSON
digests of the plan and diagnostic without a GPU or private artifacts.

```bash
export PYTHONPATH=src
python scripts/plan_decision_sft.py
python -m pytest -q tests/test_decision_plan.py tests/test_grpo_targets.py
```

With the pinned SFT tokenizer, original corpus, token export, frozen
protocol and step-238 handoff locally available, independently rebuild
the coverage and compare the whole plan on CPU.

```bash
python scripts/plan_decision_sft.py --rebuild > /tmp/decision-sft-plan.json
diff -u docs/data/decision-sft-plan.json /tmp/decision-sft-plan.json
```

Neither command trains a model or evaluates Test.

## Week 4D.1 local trainer

Use the [continuation CLI](../scripts/run_decision_sft.py) from the repository
root with the pinned `train` extra installed. The default command audits the
private data on CPU. The separate `tiny` command needs only the public plan
and diagnostic. It trains two randomly initialized, one-layer Qwen3 models
with identical initial parameters on synthetic calls, then checks their
artifacts. These runs exercise the software and provide no evidence about
Full 238 or risk calibration.

```bash
export PYTHONPATH=src
python scripts/run_decision_sft.py tiny --out "$(mktemp -d)"
python scripts/run_decision_sft.py audit
```

The [data audit](../src/skepticrl/training/decision_data.py) rebuilds the
frozen plan and compares each emitted training row with the original
Full span. It verifies the ordered decision positions and the validation
fingerprint. On the original export it covers all 5,110 calls in each arm,
with 546 changes to the loss weights and identical labels and input tokens.
The tests also compare gradients against an explicit next-token objective
and interrupt a tiny run before step 11. Replaying from step 8 reproduces
the uninterrupted CPU run's final weights and validation losses.

### Running the frozen comparison on CUDA

Both training commands require the original private SFT inputs used for
the rebuild above, the Full 238 handoff under `artifacts/3d3`, and the
pinned Qwen snapshot in the offline HF cache. Run the arms sequentially
on one GPU in the same environment. These commands are for the separate
GPU phase. No GPU continuation has run in 4D.1.

```bash
export PYTHONPATH=src
python scripts/run_decision_sft.py train --arm continued_full
python scripts/run_decision_sft.py train --arm decision_weighted
python scripts/run_decision_sft.py check
```

The [loader](../src/skepticrl/training/decision_model.py) verifies the
three base shards and the parent adapter files, then checks the exact
FP32 LoRA tensors on the BF16 base. It scores all 16 fixed Full probes
on this model before any update. The shared experiment record binds the
pair to the same GPU UUID, runtime, starting weights, schedule and
validation targets. Each arm creates its own optimizer. The CLI exposes
no overrides for the multiplier, update count or learning rate.

The [trainer](../src/skepticrl/training/decision_trainer.py) writes under
`artifacts/training/v1/decision-sft/continuation/<arm>` by default. The
synthetic runs use `tiny/<arm>` under their output root. Each update
records target weight, number of decisions, gradient norm, timing and
unweighted NLL sums over all targets and the first decision tokens.
These sums reconstruct the weighted objective for that update. The two
objectives use different weights. Compare the unweighted readouts and
the later paired evaluations across arms. Training averages span changing
parameters. The first-token loss also differs from the complete tool-name
NLL measured on a fixed model in the [audit](sft-decision.md).

Every eight updates the trainer saves an adapter, AdamW state, Torch RNG
state, progress and a manifest in a single directory rename. For an
interruption, repeat the affected `train` command with `--resume` and the
same output root. The loader checks Full again before restoring the latest
complete checkpoint. Incomplete work after that save is replayed. An
existing summary must agree with the final checkpoint. There is no
performance-based stopping or automatic switch to the other arm.

Only step 48 includes unweighted validation on all 100 held-out dialogues.
Keep the shared `experiment.json`, both arms' `config.json` and `summary.json`,
and both complete `step-000048/` directories including `state.pt` for
offline verification. With the original private audit inputs available,
`check` replays the parent gates on CPU from saved scores, verifies file
hashes and recomputes the update and validation accounting. It rejects
unchanged or identical final adapters. A successful check establishes
completion of the pair. Dev evaluation and Test admission remain separate.
