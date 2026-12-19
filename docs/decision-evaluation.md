# First-decision weighting and low-risk verification

**HOLD. Full 238 remains the primary model.** At 1% stated risk, weighting
the first choice reduced checks from 261 to 240 on 349 paired Dev histories.
The starting model made 195 checks. Weighting therefore offset 21 of the
66 additional checks associated with ordinary continuation. Neither
continuation enters Test.

[Original design](decision-sft.md) · [Public aggregate](data/decision-sft-dev.json) ·
[Reproduce the results](#reproduce-the-public-results) · [中文分析](analysis.zh-CN.md)

## Week 4D.4 results

We started both arms from the same Full 238 adapter, reset the optimizer
and trained for 48 updates on the same 768 dialogues. The ×10 arm gave
extra weight to one token at each of 546 discretionary choices, including
both direct computation and verification. All other supervised tokens
kept unit weight. The [frozen design](decision-sft.md) set the weight,
final update and admission rules before training.

![At 1% risk, Full checked 55.9%, ordinary continuation 74.8% and weighting 68.8%. The log odds gap was largest for weighting.](images/decision_sft.png)

### What changed on the same histories?

Only the displayed risk changed within each clean history. A greedy
check requires a valid evidence receipt on the first discretionary call.
G measures how much the mean log odds of checking versus computing rise
from 1% to 80% risk, using complete tool-name scores.

| Policy | Checks at 1% | At 10% | At 80% | Greedy gap (pp) | G |
|---|---:|---:|---:|---:|---:|
| Full 238 | 195/349 (55.9%) | 284 (81.4%) | 345 (98.9%) | 43.0 | 0.7705 |
| Continued ×1 | 261/349 (74.8%) | 342 (98.0%) | 349 (100%) | 25.2 | 1.5472 |
| Weighted ×10 | 240/349 (68.8%) | 339 (97.1%) | 349 (100%) | 31.2 | 1.6788 |

| Paired contrast | Change at 1% in pp [95% CI] | Check → direct | Direct → check | Change in G [95% CI] |
|---|---:|---:|---:|---:|
| ×10 minus ×1 | −6.0 [−10.0, −1.7] | 39 | 18 | +0.1316 [+0.1005, +0.1676] |
| ×10 minus Full | +12.9 [+7.4, +18.6] | 26 | 71 | +0.9083 [+0.8733, +0.9449] |
| ×1 minus Full | +18.9 [+14.0, +24.4] | 16 | 82 | +0.7767 [+0.7402, +0.8087] |

**The two comparisons answer different questions.** Comparing ×10 with
×1 isolates the incremental effect of weighting. It reduced mean check
log odds at 1% by 0.1083 while the change at 80% was +0.0233
[−0.0015, +0.0501]. Ordinary continuation already accounted for
0.7767 of the total 0.9083 increase in G over Full.

**A larger G can coexist with more low-risk checks.** Compared with Full,
×10 raised mean conditional check probability from 49.34% to 51.31% at
1% risk and from 67.27% to 84.27% at 80%. The high end had room for only
four additional greedy checks. The low end gained 45. That explains why
the greedy gap narrowed even though G grew. All intervals describe
variation across histories or tasks for **one training seed**.

### Did low-risk fit improve on supervised inputs?

Adaptive+ supplies the original Standard labels. The table counts checks
at 1% risk. Full saw all 111 Train examples in the original SFT run.

| Original prefixes | Adaptive+ | Full 238 | Continued ×1 | Weighted ×10 |
|---|---:|---:|---:|---:|
| Train (111) | 4 | 48 | 55 | 48 |
| Seen again during continuation (51) | 4 | 25 | 27 | 25 |
| Remaining Train (60) | 0 | 23 | 28 | 23 |
| Validation (7) | 0 | 3 | 3 | 2 |

On the 111 Train inputs, mean negative log likelihood of the teacher's
complete tool name fell from 0.6534 for Full to 0.6414 for ×1 and 0.6252
for ×10. Relative to Full, ×10 corrected 11 route errors and introduced
11 others. Even on the revisited subset, the number of checks was
unchanged. The seven validation examples give little information about
transfer. This single intervention leaves the source of the excess
checks open.

### What did the extra checks cost?

| Metric | Full 238 | Continued ×1 | Weighted ×10 |
|---|---:|---:|---:|
| Success, all Dev episodes | 193/200 | 192/200 | 194/200 |
| Mean tool cost, all Dev episodes | 9.65 | 10.26 | 10.46 |
| Deployment success | 119/120 | 120/120 | 120/120 |
| Deployment tool cost, total | 1,114 | 1,239 | 1,265 |
| Deployment utility, failures included | 0.802041 | 0.800521 | 0.796096 |
| Checks on 1–5% deployment tasks | 28/48 | 39/48 | 41/48 |
| Mean cost on those 48 tasks | 6.31 | 7.60 | 8.10 |
| Complete successful triplets | 17/20 | 16/20 | 17/20 |
| Observable fault recovery | 14/14 | 14/14 | 14/14 |
| Valid refusals | 25/28 | 24/28 | 25/28 |
| False refusals | 0/172 | 0/172 | 0/172 |
| Episodes with format errors | 0/200 | 0/200 | 0/200 |

The 48 deployment tasks use their original risks and count evidence at
**any turn**. The 349-history experiment fixes risk to 1% for the low
endpoint and scores **one choice**. These panels overlap, and their
different denominators and outcomes matter. All three models solved the
48 tasks. Their total costs were 303, 365 and 389. This band accounts for
24 of the 26 extra cost units for ×10 relative to ×1 on deployment.

Compared with Full, ×10 gained one success across 200 episodes
(+0.5 pp [−2.5, +3.5]). Its mean utility on the 120 deployment episodes
fell by 0.00595 [−0.026, +0.025]. The interval includes zero. The
[admission rule](decision-sft.md#admission-to-the-locked-id-test) uses the
unrounded point estimate, so this result fails the utility requirement
even though the direction of the population effect remains uncertain.

## Week 4D.5 decision and Week 5 handoff

The weighted arm passed the continuous comparison, both endpoint
validity checks, high-risk checking, triplet success, recovery, refusal
and formatting requirements. It missed **three** requirements.

| Frozen requirement | Weighted result |
|---|---:|
| At most 104 checks at 1% | 240, exceeding the cap by 136 |
| Greedy gap of at least 65 pp | 31.2 pp |
| Deployment utility at least that of Full | 0.796096 vs 0.802041 |

The low-risk and gap misses are linked. With high-risk checks at 100%,
the low-risk rate alone limits the greedy gap to 31.2 pp. The control
was never eligible for admission. Training ends here, with no further
weight search or checkpoint selection.

The [public verdict](data/decision-sft-dev.json) records the five policies
in `admission.test_arms`. Keep **Base, Full 238 (primary), Selective 238,
paired GRPO step 3 and Adaptive+**. Before inspecting any ID Test results,
fix the [Week 5 comparison](grpo-pilot.md#evaluation-after-pilot) on the
same 2,200 tasks with identical greedy HF settings for the four models
and rule replay for Adaptive+. Include failures in utility on the 1,000
risk-sampled tasks. Report paired GRPO minus Full regardless of sign.
Measure the 1%, 10% and 80% curve separately on eligible clean Test
histories, with the actual denominator. No Test or OOD outcomes entered
the Dev decision.

## Reproduce the public results

From the repository root, the [audit](../scripts/audit_decision_sft.py)
checks the published digest and frozen plan, then reapplies the original
rule to both arms. The table command prints the full paired comparisons.
The [figure](../scripts/plot_decision_sft.py) requires the `plot` extra.
These commands use only public files and require no GPU.

```bash
PYTHONPATH=src python scripts/audit_decision_sft.py
PYTHONPATH=src python scripts/audit_decision_sft.py --tables
python scripts/plot_decision_sft.py
```

The private [CPU replay](#verify-locally-and-read-the-report) checked the
original Full reference, both final adapters, 4,810 new decisions and
400 new episodes. Replaying a fresh copy reproduced both local reports
byte for byte. After that check, set `RESULTS` to the verified directory
containing `report.json`. The export below accepts only the reviewed
aggregate. It excludes device and run metadata, model probes and raw rows.

```bash
PYTHONPATH=src python scripts/audit_decision_sft.py --report "$RESULTS/report.json" > dev-replay.json
cmp dev-replay.json docs/data/decision-sft-dev.json
```

## What the training records establish

| Week 4D.2 readout | Continued Full | Decision-weighted |
|---|---:|---:|
| Updates from Full 238 | 48 | 48 |
| Discretionary tokens / all labels | 546 / 268,996 | 546 / 268,996 |
| Mean training NLL at those 546 tokens | 0.738828 | 0.733867 |
| Unweighted validation loss, all 32,587 tokens | 0.00161307 | 0.00167202 |
| Unweighted validation loss, 3,615 optional tokens | 0.01355791 | 0.01353199 |
| Unweighted validation loss, 28,972 required tokens | 0.00012264 | 0.00019218 |

The training average spans changing weights. Validation covers all
100 dialogues and mixes decisions with many other targets. Neither
readout tells us how the final adapters act on a particular history.

## Three readouts for each final adapter

| Panel | Inputs per arm | Question |
|---|---:|---|
| Original SFT prefixes | 1,291 Train and 67 validation | Did the model learn the teacher's route and tool? |
| Clean Dev histories | 349 × 3 levels | Does raising only the displayed risk change checking? |
| Standard AB Dev episodes | 200 | Are utility, recovery, refusals and formatting preserved? |

For each of the **2,405 first decisions** per arm, generate a fresh
greedy answer with thinking off. Re-execute its action in an isolated
copy of the original post-scan environment. A check needs a valid receipt.
Separately score the four complete tool names after the fixed opening at
temperature one. The diagnostic scores never constrain generation.
The earlier audit also included edited Train and validation risks.
Here only Dev uses risk interventions, at 1%, 10% and 80%.

Compare each new model with Full 238 and compare Decision-weighted
directly with Continued Full. Only the latter comparison controls for
extra training. At 1% risk, separate the 51 Train decisions revisited
in continuation from the other 60 that Full already saw. Show the seven
validation decisions separately. Count corrected routes and new errors
in both directions. Use Dev to assess transfer.

For each Dev history the log odds compare the summed probability of the
three evidence names with that of compute. The change in mean log odds
from 1% to 80% is G. The endpoint midpoint captures a shared shift.
Report the two adjacent changes as well. The paired 95% intervals use
1,000 common draws of whole histories with seed 42. The multi-turn
comparison follows the [compact protocol](sft-compact.md), with triplets
kept together. These intervals quantify task variation for one seed.

## Run from the repository root

The [CLI](../scripts/evaluate_decision_sft.py) has five separate commands.
The public plan requires only the base installation. The other commands
use the pinned `train` extra and private inputs. Keep all requests,
weights, raw outputs and run metadata outside version control.

```bash
export PYTHONPATH=src
python scripts/evaluate_decision_sft.py plan
```

### Prepare locally

Provide the original [SFT audit inputs](sft-decision.md), frozen training
data and tokenizer, the Dev split and the original Full 238 handoff in
`artifacts/3d3`. Set `TRAINING` to the archived 4D.2 directory containing
`continuation/`. Set `FULL_DEV` to the 3D.4 `hf-dev` directory,
`FULL_REQUESTS` to the original 5,136-line request file, and `FULL_RESULTS`
to its sealed score directory.

```bash
python scripts/evaluate_decision_sft.py prepare \
  --training "$TRAINING" --full-dev "$FULL_DEV" \
  --full-requests "$FULL_REQUESTS" --full-results "$FULL_RESULTS"
```

Preparation verifies both final checkpoints, the original Full archives,
the split and the exact membership of the 51/60 subsets. It writes only
messages, tool schemas and a generation flag per line to
`artifacts/decision-evaluation/requests.jsonl`. The historical Full
decisions and scores are the reference for that model alone.

### Smoke and collect on one GPU

Use the pinned offline Qwen3-4B snapshot with BF16, SDPA, Torch 2.8.0,
CUDA 12.8, Transformers 4.57.3 and PEFT 0.17.1. The GPU needs the
prepared request file, the Dev manifest and cases, the pinned tokenizer,
the Full plan, probe reference and Full 238 adapter, plus the two
`continuation/<arm>/step-000048/adapter` directories under `TRAINING`.
The original corpus, optimizer states and historical model outputs
stay local. Use the same project code and public freeze files on both machines.

```bash
python scripts/evaluate_decision_sft.py smoke --training "$TRAINING"
```

Each invocation checks the three base shards, all adapter file hashes,
the 16 Full probes and the loaded PEFT tensors. Both continuations
remain unmerged. Smoke runs six first decisions and six episodes per
arm, then exits without writing a comparison. Inspect its output before
starting the full collection separately.

```bash
python scripts/evaluate_decision_sft.py collect --training "$TRAINING"
```

The default output is `artifacts/decision-evaluation/results`. One
process runs both arms in order. After an interruption, repeat the
same command in the same runtime on the same GPU. It verifies existing
chunks of up to 16 decisions and individual episode files, then fills
missing slots. A mismatched experiment or a corrupt slot stops the run.
A different GPU or runtime requires a fresh output directory. Once
`complete.json` exists, copy the entire results directory back for review.

### Verify locally and read the report

Use the original local archives and the prepared request file. If using
custom paths, pass the same `--requests` file and point `--out` to the
downloaded results directory.

```bash
python scripts/evaluate_decision_sft.py check \
  --training "$TRAINING" --full-dev "$FULL_DEV" \
  --full-requests "$FULL_REQUESTS" --full-results "$FULL_RESULTS"
```

The CPU verifier checks the saved probe, per-slot bindings and aggregate
digests, validates the stored scores, decodes generated token IDs and
replays every action. It writes `report.md` and `report.json` beside the
seal. CPU replay cannot recompute neural scores. A completed check can
still report a failed Dev criterion.

The [original admission rule](decision-sft.md#admission-to-the-locked-id-test)
uses unrounded estimates and lists each failed criterion separately.
Only Decision-weighted can add a sixth policy, and only if it clears
every requirement, including G strictly above both references. No
command reads Test or OOD examples or starts another training run.

## Local replay check

Feeding the archived Full 238 outputs into both sides of the comparison
reproduced 195, 284 and 345 checks out of 349, G of 0.7705459872986384
and utility of 0.8020411848643219. All paired risk differences and
intervals collapsed to zero. This checks the comparison against a known
reference. It provides no new model scores.
