# Full 238 checks too often on its own low-risk training inputs

At 1% stated risk, **Full 238 checked 48 of 111 original Train inputs.
Adaptive+ checked four.** Adaptive+ is the SFT teacher for these Standard
decisions. Full checked on all four of those examples and on 44 of the
107 direct-computation examples. Even on those 107 examples alone, Full
gave checking 47.0% mean conditional probability.

The gap is already present on supervised inputs. After accounting for
page mix, we see little additional deterioration on new histories. The
direction of the response to risk transfers to every paired Dev history.
This post-hoc finding motivates the [Week 4D.0 comparison](decision-sft.md).
Full 238 remains the primary model and the paired GRPO stop stands.

[Verified aggregates](data/sft-decision-audit.json) ·
[Original preparation snapshot](data/sft-decision.json) ·
[Chinese analysis](analysis.zh-CN.md)

![Original Train check rates across ten risk levels and clean 1% rates standardized to Dev page counts](images/sft_decision.png)

## What Full learned on the original prefixes

The first decision follows the primary scan and any required merges.
These inputs match the SFT prefixes token for token. Full supervised each
choice. “Extra” and “missed” use Adaptive+ as the reference. The 1% row
is part of the 1–5% band. Different risk levels here contain different tasks.

| Stated risk | Adaptive+ checks | Full checks | Extra | Missed |
|---|---:|---:|---:|---:|
| 1% | 4/111 | 48/111 | 44 | 0 |
| 1–5% | 99/500 | 258/500 | 180 | 21 |
| 7.5% | 121/158 | 122/158 | 22 | 21 |
| 80% | 104/105 | 99/105 | 0 | 5 |
| All risks | 833/1,291 | 947/1,291 | 212 | 98 |

At 7.5%, nearly equal totals hide 43 disagreements. At 80%, both
policies agreed on whether to check in 100/105 cases and chose the same
tool in only 34/105. Adaptive+ made 69 replica reads and 35 counts.
Full used a count for all 99 checks. A different route may still recover
the correct answer. A first action alone cannot establish utility.

## Generalization at 1% risk

Restrict the comparison to clean histories. The first two rows partition
the 944 Train histories at 1%. Each edited history originally had a
different risk. The last two columns use the Dev page counts as weights
for every row, with 3 one-page, 171 two-page and 175 three-page histories.

| History | Full, observed | Two pages | Three pages | Full, reweighted | Conditional check probability, reweighted |
|---|---:|---:|---:|---:|---:|
| Original Train | 47/108 | 16/39 | 22/30 | 57.1% | 49.2% |
| Edited Train | 406/836 | 106/277 | 212/277 | 57.4% | 49.5% |
| Dev | 195/349 | 69/171 | 126/175 | 55.9% | 49.3% |

Single-page histories account for 39/108 original clean Train inputs and
3/349 Dev inputs. The raw difference of 55.9% versus 43.5% therefore
mixes changes in population and behavior. After standardization the
Dev minus original Train gap is −1.2 percentage points (exploratory 95%
interval [−13.0, +11.0]). Against all 944 Train histories at 1%, the gap
is −1.5 points [−7.6, +4.5]. These intervals allow some generalization loss.
Only seven original validation examples have 1% risk. Full checked three.

The [offline analysis](../src/skepticrl/training/decision_audit.py)
independently resamples histories within split and page count, holding
Dev weights fixed (10,000 draws, NumPy seed 20261218, percentile intervals).
This describes history variation for a single checkpoint. Page count
can also track row count, context length, cost and remaining budget.
Only the public risk field changes experimentally within a history.

## Risk response on fixed clean histories

These columns average **conditional tool-name probabilities**. The last
two columns count histories whose probability increases between the
endpoints or increases strictly at both steps. The gap averages the
within-history change in log odds from 1% to 80%.

| Split | 1% | 10% | 80% | Log-odds gap | Endpoints increase | Strictly increasing |
|---|---:|---:|---:|---:|---:|---:|
| Train | 48.8% | 57.2% | 66.2% | +0.748 | 944/944 | 896/944 |
| SFT validation | 50.0% | 57.6% | 66.4% | +0.696 | 50/50 | 48/50 |
| Dev | 49.3% | 56.9% | 67.3% | +0.771 | 349/349 | 326/349 |

Greedy decisions can change abruptly near a tie. On Dev, the conditional
probability rises by 17.9 percentage points while the greedy receipt
rate rises by 43.0 points. All three columns below use the same 349
histories. The underlying HF calls come from the original compact run.

| Risk | Adaptive+ checks | Full checks | Full only | Adaptive+ only | Same route | Same tool |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 8 | 195 | 191 | 4 | 154 | 154 |
| 10% | 313 | 284 | 23 | 52 | 274 | 274 |
| 80% | 349 | 345 | 0 | 4 | 345 | 140 |

At 80%, Adaptive+ chose 208 replica reads and 141 counts. Full chose
one replica read, 344 counts and four direct computations. The archive
check replays all 200 Full episodes plus the 1,047 risk calls. All 94
overlapping clean episodes match their original prefix tokens. All 23
on-grid overlaps also match the call name and arguments. Each contributes
once to its risk cell.

## How a low token loss can hide decision errors

Each epoch contained 665,830 supervised target tokens. Only 1,291
positions (0.194%) opened a discretionary tool name, including 111
positions (0.017%) at 1% risk. Position counts alone cannot measure
gradient contributions.

Using raw probabilities of complete Adaptive+ tool names after the fixed
opening, mean negative log likelihood was 0.761 on original Train inputs
and 0.768 on validation. The 67 validation choices cost 51.48 nats.
Dividing by all 32,587 validation target tokens gives 0.00158, close in
scale to the [recorded overall loss](sft-audit.md#training-and-validation)
of 0.001732. This comparison uses separate RTX 5090 and A40 forward passes.
It illustrates dilution without providing an exact loss decomposition.
This audit cannot isolate the effects of training duration, lesson mix or
weighting.

## Which histories answer which question?

| Split | Original discretionary calls | Of which clean | Matched clean histories | Distinct requests |
|---|---:|---:|---:|---:|
| SFT Train | 1,291 | 944 | 944 | 3,887 |
| SFT validation | 67 | 50 | 50 | 202 |
| Dev | — | — | 349 | 1,047 |

- **Original prefix fit.** Keep Standard calls marked `optional_route` by
  the frozen supervisor. Full supervised these calls. Exclude instructed
  checks, visible conflicts and constrained choices. Count each dialogue
  once and check the exact input IDs against its original SFT turn.
  Adaptive+ checked 4/111 original 1% Train calls, including 3/108 on
  clean cases. Clean validation has only seven original 1% calls.
- **Response to a changed risk.** Hold a clean history fixed, change only
  the stated risk to 1%, 10% and 80%, and rerun Adaptive+ at each level.
  Only the original risk is a training example. An on-grid original is
  evaluated once and enters both summaries. A new risk on a seen history
  tests generalization to that combination. Dev uses the exact
  [compact panel](sft-compact.md).

## Measurements

The run used unmerged Full 238 on the pinned Qwen3-4B revision, HF BF16
SDPA, RTX 5090, Torch 2.8.0, CUDA 12.8, Transformers 4.57.3 and PEFT
0.17.1. Against the A40 reference the [16-probe gate](sft-evaluation.md)
passed with RMSE 0.12259 and maximum absolute error 0.61977 across **all
33 token positions**. Earlier high-probability-only comparisons used a
different subset and backend. The minimum summed mass of the four tool
names was 99.81%. No optimizer, Test or OOD outcomes entered this audit. Requests contain only the wire messages, tool
schemas and a scheduling flag. The model sees only the messages and tools.

1. Generate one unforced greedy call for each of 4,089 SFT inputs using
   Standard AB, thinking off, 512 tokens, no repair. Reuse the original
   HF greedy calls for all 1,047 Dev inputs. Re-execute each call on a copy
   of its own post-scan environment. Count only valid primary counts,
   primary metadata or replica receipts as checks. Invalid and other
   outcomes stay in the denominator and earn no agreement credit.
2. Separately score all tokens of each of `compute`, `count_orders`,
   `query_replica` and `get_metadata` after the same forced call opening
   on all 5,136 inputs. Sum the name token log probabilities at temperature
   one. Normalize over those four complete names before averaging across
   inputs. Report the mean conditional check probability, mean check
   log odds, and mean and minimum unnormalized mass. This measures a
   tool-name preference conditional on the opening, without evaluating
   arguments or pretending that a receipt was obtained.
3. Report 80% minus 1% differences within complete triplets. Greedy
   changes reuse the compact panel's paired bootstrap. Show continuous
   changes together with greedy flips to expose near ties.

## Reproduce

The public JSON contains aggregates only. Rebuild the chart with the
plot extra and run the diagnostic tests with the train extra.

```bash
python scripts/plot_sft_decision.py
python -m pytest -q tests/test_decision*.py
```

### Private inputs

Run from the repo root with `PYTHONPATH=src` and the pinned `train`
extra. Local preparation requires the frozen SFT corpus, tokens, protocol,
Dev manifests, tokenizer, original Full archive and step-238 handoff.

```bash
export PYTHONPATH=src
python scripts/diagnose_sft.py prepare --archive "$HF_DEV" > /tmp/decision-plan.json
diff -u docs/data/sft-decision.json /tmp/decision-plan.json
```

The GPU needs the code, locked environment, pinned base in the Hugging Face
cache, tokenizer, `artifacts/3d3/{plan,reference}.json`, the Full adapter
under `artifacts/3d3/train/full/step-000238/adapter`, and the prepared
`artifacts/first-decision/requests.jsonl`. Keep these inputs and the raw
results private. The Mac launcher passes explicit request and result paths.

```bash
python scripts/diagnose_sft.py smoke
python scripts/diagnose_sft.py collect
```

Smoke warms up generation and times eight calls per workload. It does
not contribute results. Collection checkpoints each 16 requests. Repeating
`collect` validates completed chunks and continues on the original GPU and
stack. Transfer the results directory back to the same local checkout.

```bash
python scripts/diagnose_sft.py check --archive "$HF_DEV" > /tmp/decision-report.json
diff -u docs/data/sft-decision-audit.json /tmp/decision-report.json
```

The offline check verifies the archive digests and probe scores, rebuilds
the requests and environments, decodes saved tokens, and recomputes the
aggregates. It does not repeat neural inference.
