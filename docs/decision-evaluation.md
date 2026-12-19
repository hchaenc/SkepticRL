# Week 4D.3 · Evaluate the two SFT continuations

The [frozen comparison](decision-sft.md) asks whether weighting the first
discretionary token helps beyond 48 more ordinary SFT updates. Both
continuations finished on an RTX 5090. The two final adapters and their
training records passed offline verification. **Their Dev results are
pending.** Full 238 stays the primary model.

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
