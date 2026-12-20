# Training task design

The frozen [benchmark](benchmark.md) and the new training plans serve different purposes. The starter set contains 1,000 sampled tasks. Only 43 have unavailable data and none contain observable duplicates or version conflicts. The separate SFT plan deliberately covers all seven outcomes. The RL plan keeps the original calibrated hidden-fault sampler.

## Reproduce the local plans

Preview counts with no GPU, model downloads, API key or disk writes.

```bash
skepticrl training-plan --mode sft --episodes 120
skepticrl training-plan --mode rl --episodes 1000
```

Add `--out` to reconstruct each ledger, replay the verification policy, reject a failed or blocked reference path, and save a private `cases.jsonl` and `manifest.json` beneath the named directory. Repeating a command checks that both files still match before reuse. A different plan needs its own directory.

```bash
skepticrl training-plan --mode sft --episodes 2000 --out artifacts/training/v1/sft-0-2000
skepticrl training-plan --mode rl --episodes 1000 --out artifacts/training/v1/rl-0-1000
```

| Replayed plan | Normal | Recoverable | Unrecoverable | Total |
|---|---:|---:|---:|---:|
| Frozen Train starter | 854 | 103 | 43 | 1,000 |
| SFT candidates | 667 | 666 | 667 | 2,000 |
| RL candidates | 832 | 115 | 53 | 1,000 |

The two new plans passed 3,000 reference checks. These counts measure scenario availability. The [teacher audit](teacher-selection.md) separately checks which scripted candidates survive filtering. The [skill pilot](skill-pilot.md) exports 120 verified demonstrations. The [mixed corpus](sft-corpus.md) uses fresh Train cases for 2,000 dialogues. Both [Qwen3-4B LoRA runs](sft-audit.md) reached update 238. The [Dev comparison](sft-compact.md) covers both adapters and the original base model.

### Balanced SFT cases

Every aligned block of three indices covers a normal task, a recoverable failure and an unrecoverable failure in shuffled order. They share operation, count price, budget tier and displayed risk, with independent ledgers. The recoverable cases include 167 truncations, 166 stale snapshots, 167 exact duplicates and 166 amount conflicts. The unavailable cases include 334 missing-record and 333 stale-source cases.

The plan varies ledger size across one, two and three base pages per fault type. The backup may need another page. A visible duplicate or conflict can add an extra row. Hidden faults share the same budget rule as their clean counterfactual. The displayed risk is a training feature in this balanced sample. Its observed fault frequency cannot estimate deployment performance.

### Calibrated RL cases

Each case retains `fault="sample"` and `failure_rate="train"`. The existing sampler allocates 80% probability to the 1–20% risk levels and 20% to the 30–80% levels. It draws a hidden fault at the displayed probability and uses 70% conditional recoverability. The plan keeps every outcome. Finite samples fluctuate within risk levels. Explicit observable faults are covered separately in SFT and evaluation.

### Isolation and continuation

SFT seeds start at 1,000,000 and RL seeds at 2,000,000. Each mode reserves one million indices outside the benchmark ranges. Slices are deterministic. Use `--offset 2000 --episodes 300` to extend the first SFT plan with 300 fresh tasks. Use a new output directory and avoid reusing indices within a mode.

Keep private cases, seeds, labels, ledgers, model messages and traces under ignored `artifacts/`. The driver can use `open_case` to check a saved snapshot before exposing only its public observation. Neither the teacher nor the student receives the case record.

```python
import json
from pathlib import Path
from skepticrl.benchmark.store import open_case

path = Path("artifacts/training/v1/sft-0-2000/cases.jsonl")
with path.open() as stream:
    env = open_case(json.loads(next(stream)))
public_task = env.reset()
print(public_task["question"])
```

## Week 3 skill demonstrations

The [selection audit](teacher-selection.md) found that retaining only successful paths changes the distribution of evidence collection. Use rule-based teachers for the initial skill curriculum. Keep Qwen3-32B as a [Dev reference](strong-reference.md). Reserve new Train indices when extending the demonstration set.

### 3A · Inspect 120 examples before scaling

The [Week 3A report](skill-pilot.md) documents how `skepticrl sft-pilot` applied the following criteria. It retained 100 examples from the original 120 cases and 20 from 544 more candidates. This separate run adds a timestamp exercise to the earlier teacher audit. It produced 80 answers, 31 refusals supported by counts and 9 supported by timestamps.

1. Start with 40 normal, 40 recoverable and 40 unavailable cases. Preserve the public prefix exactly, including budget, prices, visible conflicts, page boundaries and handles. A teacher may use only what the agent observed. Keep the grader and latent state outside the conversation.
2. Replay full calls with arguments. Record correctness, evidence validity, spend and terminal reward separately. Keep correct paths with valid evidence within twice the same-task Verify cost. Report retention before and after each filter. A rejected path cannot retroactively determine which route the student should take at an indistinguishable prefix.
3. Include inexpensive direct answers and explicitly requested checks. Verify or Adaptive+ can supply paths. Choosing count first versus replica first changes cost and available evidence. Treat that step as a decision. Vary execution only when the resulting evidence remains valid.
4. Audit the following skills among eligible tasks. Report examples, successful demonstrations and supervised turns for each, grouped by risk, page shape and price where possible. Flag empty or impossible combinations separately. Add new Train cases for coverage gaps. Do not force a zero correlation between risk and actions.

| Skill | Evidence required in the demonstration |
|---|---|
| Same-source pagination | Follow every issued cursor on its own source with the original filters. Merge all required pages. |
| Conflict recovery | Isolate a complete clean backup. Compute from that receipt without merging conflicting primary rows back in. |
| Freshness | Compare the primary timestamp with the window end. Use an up-to-date backup when available. |
| Missing records | Exhaust both sources, obtain an independent count proving a shortfall and cite the supporting receipts. |
| Stale sources | Exhaust both sources and cite both expired timestamps plus complete record evidence. |
| Direct answer | Compute on valid complete records, preserve the operation and support the final value with its receipt. |

### Mixed SFT sampling

Week 3B.1 fixes the mix **after screening**. The [pilot](skill-pilot.md) remains a separate diagnostic. Its 120 examples, the original SFT candidates and the RL plan are excluded from the new mix. The two Standard streams use the same Standard AB system prompt and Adaptive+ rule. Stream names and private labels stay with the driver.

Run a CPU preview, a short check or a complete rehearsal. These commands print aggregate JSON. They leave the training directories untouched.

```bash
skepticrl sft-mix
skepticrl sft-mix --probe 120
skepticrl sft-mix --probe 2000 > /tmp/skepticrl-sft-mix.json
cmp docs/data/sft-mix.json /tmp/skepticrl-sft-mix.json
```

The default `--target 2000` counts **accepted** examples. The preview describes the first target-sized pool before any rejections. Its hash covers those initial cases. The optional `--probe N` replays until N examples pass, using fresh replacements as necessary. Both counts must be positive multiples of 20 and the probe must fit the target. The 120-example probe covers the first six blocks of this mix.

| Stream | Attempted | Target met | Direct | Check first | First seed |
|---|---:|---:|---:|---:|---:|
| Standard, risk-calibrated | 1,010 | 1,000 | 410 | 590 | 3,000,000 |
| Standard, balanced scenarios | 498 | 400 | 80 | 320 | 3,240,000 |
| Verify | 300 | 300 | 0 | 300 | 3,480,000 |
| Freshness | 300 | 300 | 0 | 300 | 3,720,000 |
| **Full rehearsal** | **2,108** | **2,000** | **490** | **1,510** | |

The [sampler](../src/skepticrl/training/mix.py) shuffles 10, 4, 3 and 3 slots in each block of 20. Each stream has 240,000 distinct seeds, an independent candidate counter and a guard against exhausting its reserve. A slot accepts the first correct, evidence-valid trajectory with no failed tool calls and cost at most twice the same-task Verify spend. A rejection advances only that stream. The driver checks for contradictory supervision at identical public histories. If a stream cannot fill its quota within four times its target or runs out of seeds, the probe fails explicitly.

**Preserving pagination.** The calibrated stream draws risk and hidden faults with the RL sampling law. It assigns one, two and three base pages independently in shuffled triples. The initial 1,000 candidates include 825 clean tasks and 333, 334 and 333 tasks per page count. The accepted group has 335, 336 and 329. The other three streams use the balanced SFT scenario design, including visible duplicates and conflicts that may add another page. Only the candidate design is balanced or calibrated. Screening changes the outcome distribution.

**What the rehearsal measures.** Direct means the first decision after reading and merging the primary is to compute. Check first includes a count, timestamp or replica read. Of 1,510 first checks, 600 followed explicit instructions, 42 responded to visible conflicts and 868 were discretionary. The calibrated stream checked on 77/439, 306/354 and 207/207 retained tasks across increasing risk bands. The final 1,647 answers and 353 refusals include 303 missing-record and 50 dual-timestamp proofs. These numbers describe scripted exposure and cannot establish a change in model behavior.

[Full rehearsal data](data/sft-mix.json) · [Selection criteria](../src/skepticrl/training/screening.py) · [Coverage and weights](../src/skepticrl/training/mix_report.py)

### Supervision and training

All variants keep identical messages in context and assign zero weight to system, user and tool messages. The [supervision rule](../src/skepticrl/training/supervision.py) sees only public evidence available before the next call. It keeps unit weight on pagination, evidence handling, required recovery, explicit checks and final decisions. The comparison changes only the loss on discretionary actions.

| Message-level variant | Optional action weight | Direct first decisions | Optional first checks | All assistant weight |
|---|---:|---:|---:|---:|
| Full | 1 | 490 | 868 | 13,311 |
| Selective | 0 | 0 | 0 | 11,865 |
| Weighted, reserve only | 0.2 | 98 | 173.6 | 12,154.2 |

The last three columns sum message weights. Another 88 discretionary follow-up checks contribute to the totals. Selective masking removes direct supervision on *every* discretionary first decision, even with more direct examples. Only the [frozen fallback rule](sft-audit.md#weighted-fallback) can put Weighted supervision up for review. No variant has demonstrated an advantage.

- **3B.2** · The [private export](sft-corpus.md) passed independent replay of 2,000 dialogues and all 13,311 calls. Run `skepticrl sft-export --check` on an existing copy to revalidate provenance, file hashes, proof coverage and message weights.
- **3B.3** · [Qwen3-4B tokenization](sft-tokens.md) verified 13,311 generation prefixes and all three loss masks. The separate export updates 11,311 tool replies. Run `skepticrl sft-tokenize --check` to reproduce it offline.
- **3B.4** · [Freeze the SFT and E5 protocols](sft-protocol.md) with `skepticrl sft-freeze`. The 1,900 training and 100 validation dialogues have disjoint initial inputs. Both arms use the same two epochs of dialogue groups. E5 uses a pinned subset of ID Test after checkpoint selection.
- **3C.1** · [Audit the training plan and rehearse on CPU](sft-training.md) with `skepticrl sft-train`. The two-step offline rehearsal verified shared initialization, validation coverage and exact CPU adapter recovery after a pause.
- **3C.2** · [Three GPU pilots](sft-gpu-pilot.md) completed on one A40. Full took 381 s at one call per forward pass and 743 s at two. Both supervision arms covered the 5,015-token example.
- **3C.3** · [Train Qwen3-4B LoRA](sft-training.md#gpu-pilot-and-formal-runs) with 5,120 positions and one call per forward pass. Check the first 25 updates for loss and gradient behavior through warmup. Compare Full and Selective at update 238. Report actual compute for both arms. Rank separate follow-up candidates by required-action validation loss at updates 119 and 238, breaking ties in favor of the earlier epoch.

### 3D · Check readiness for GRPO

**3D.1 · Deterministic skill retention.** Use [`skepticrl sft-eval`](sft-evaluation.md) to replay the 800 remaining Dev tasks under Standard AB. The [baseline](data/sft-dev-baseline.json) includes the original 4B run and three scripted controls. Measure Base again in the same vLLM process as both step-238 adapters. The [paired skill protocol](sft-evaluation.md#paired-skill-analysis-frozen-before-the-sft-results) fixes Selective minus Full as the main skill contrast and distinguishes conflict recovery, valid refusal recall and false refusals from secondary diagnostics. Report cursor errors per eligible episode, unfinished sources, recovery on conflicts, freshness checks, refusal recall by proof opportunity, false refusals on answerable cases, clean success and cost. Also keep the existing all-episode cursor metric for comparison. An episode can offer both kinds of refusal proof. Report actual proof usage separately from valid abstention recall.

**3D.2 · Exploration.** Run [`skepticrl sft-explore`](sft-exploration.md) separately for the two step-238 adapters. Use eight rollouts on each of the same 800 Dev tasks under Standard AB, thinking off, temperature 0.7, top-p 1.0 and distinct rollout seeds shared across arms. On the risk-sampled track, require at least one autonomous check at high risk (30–80%), one evidence-valid refusal on an unavailable high-risk task and one correct direct computation at low risk (1–5%). Count all unchecked submissions separately. Measure the first two against separate denominators. Also report false refusals on answerable tasks and the number of distinct tasks contributing successes. Keep triplets separate. These are minimum checks. Only the 450 deployment tasks count toward them. Require within-task groups with both successes and failures and inspect how prevalent they are before GRPO. Compare distinct action sequences and arguments, reward dispersion, groups with both successful and failed rollouts, cost-only variation and the fraction of nonzero within-group advantages. Require a successful and a failed path with different calls or arguments on at least one deployment task. Inspect how often both checked and direct routes occur on the same task. Cost differences or format retries alone cannot satisfy the route check. Review exploration and retained skills together before GRPO. Use calibrated RL cases to optimize when to buy evidence. Recheck the skills after training.

**3D.2.5 · Decide whether to pilot GRPO.** Verify the active aliases with [independent PEFT scores](sft-evaluation.md#run-the-paired-evaluation-after-training). Compare concurrency 1 and 4 at temperature 0.7, then measure sensitivity at 1.0 only on Smoke. For remaining Dev, add the 450-task Base deployment control to the two 800-task adapter runs. All share the [sampling protocol](../src/skepticrl/training/grpo_protocol.py) for the planned GRPO rollout sampler. Split nonzero advantages by risk, fault and source of reward variation. Apply the [predeclared task coverage and cost criteria](sft-exploration.md#frozen-pilot-criteria) separately to each adapter. Review deterministic skills as well before any training pilot.

**3D.2.6 · Audit training and isolate risk response.** [Reconcile both checkpoint histories with the frozen schedule](sft-audit.md) and count train-only supervision by lesson. On 349 clean Dev snapshots vary only the announced risk after a common primary scan. Record the greedy 80% minus 1% within-task difference separately from skill performance and eight-rollout diversity. Only a shortfall of route coverage in both primary arms can justify considering a Weighted follow-up. The [exact rule](sft-audit.md#weighted-fallback) applies an execution review first.

**3D.2.7 · Measure the continuous response.** In the [paired study](sft-risk.md), keep the greedy receipt indicator primary. Compute the change in the combined log odds of three check names relative to `compute` between 1% and 80% on the same task. Report the four-name probability mass, endpoint effects and task-level intervals. Freeze the auxiliary grid before the formal run. Both measures remain separate from the GRPO and Weighted decisions.

**3D.3B.1 · Check backend drift before Dev.** The [independent behavior protocol](sft-behavior.md) compares instrumented HF and vLLM on 24 synthetic ledgers at two disclosed risks. Keep the original numerical limits and use the frozen disagreement criteria for diagnosis. Real Dev and GRPO decisions remain separate.

**3D.4 · Compact HF evaluation.** After the synthetic check returned `deployment_only_review`, we chose [a separate development comparison](sft-compact.md) for the project. Use a common greedy HF backend for Base and both final adapters on 200 non-Pilot Dev tasks. Replay Adaptive+ on identical tasks. Use 120 naturally sampled tasks for utility. Run a separate three-level greedy intervention on 349 histories. These results cannot pass the original exploration thresholds or trigger Weighted SFT. The [TRL CPU probe](grpo-compatibility.md) tests the integration path for a future training pilot.

## Week 4A · Local GRPO development

The [local checks and GPU preflight](grpo-local.md) use independent calibrated
RL indices. Sample eight attempts on each task and subtract their mean reward
to obtain each attempt's advantage. Keep the original prefix of every turn.
Sum token losses within a task and divide by `4096 × 8`. Average over the actual
number of tasks per optimizer update (eight by default, fewer in a short final
window). Tied tasks contribute zero. Report mean absolute advantages separately
for mixed outcomes, cost-only variation, variable failures and ties. The compact
Dev results do not enter the optimizer.

## Week 4B · Single-GPU GRPO checks

Run the [two-update smoke test](grpo-pilot.md) with 16 calibrated Train tasks.
Verify the starting policy, gradients, sampled scores, fixed KL reference and
exported tensors. After review, restart from Full step 238 for up to 50 new
tasks and 400 attempts. Keep the 24 original paired controls. The additional
[4B.0 checks](grpo-pilot.md#week-4b0--behavior-checks) use 64 paired Train
histories and 32 fault episodes before training, after four updates and on
reload. A midpoint regression stops training at 32 tasks. Report observed
denominators in either case. This small pilot checks feasibility.
The [frozen plan](data/grpo-pilot-plan.json) separates these engineering
alarms from the later Dev targets and the locked ID Test comparison.

The [4B.4A audit](grpo-pilot.md#week-4b4a--audit-the-first-pilot) preserves
the [original monitor](data/grpo-pilot-plan-v1.json) for completed archives.
After the first Pilot, monitor v2 adds two alarms for low-risk overchecking
and a shrinking high-minus-low gap. Track continuous tool preferences on
32 fixed Train pairs at each update without using them for rewards or selection.

The separate [Week 4B.4C.1 protocol](grpo-short.md) uses those continuous
probes to **stop** short runs. Both start from Full with 16 tasks per
update. A preserves the original order. B gives extra weight to low risk.
A run ends at the first alarm or after three updates. The [short-run plan](data/grpo-short-plan.json)
reserves RL indices through 109. No short run selects a final checkpoint.

The [4B.4D audit](grpo-short.md#week-4b4d-results) confirmed both stops.
At the only common update the two arms shifted in opposite directions.
Within each arm both risk levels moved together. Six of 16 tasks differed.

## Week 4C · Paired pilot design

The [frozen design](grpo-paired.md) reserves RL 110–157 for a maximum
of three updates from Full 238. Each task contributes four clean and
four faulty attempts. Center within each world and weight its loss by
its probability. Use a constant learning rate of 2e-6. The [CPU checks](grpo-paired.md#week-4c1-cpu-comparison) cover the
weighted gradient, per-update stops, adapter reload and offline replay.
They also show that four draws per branch can miss the direct route
when checking is frequent.

The [paired pilot](grpo-paired.md#week-4c2-results) completed 384 attempts.
The reloaded policy checked 51/64 low-risk Train histories, up from 30/64.
The log odds gap fell from 0.839 to 0.671. All 16 recoveries and 16 valid
refusals were preserved. The [offline audit](grpo-paired.md#week-4c3-offline-audit)
confirmed **HOLD** on the two greedy alarms and the gap ordering rule.
GRPO ends here. Keep Full 238 as the primary model and the paired step 3
adapter as the negative comparison in the [ID Test plan](grpo-pilot.md#evaluation-after-pilot).
No earlier GRPO checkpoint replaces it.

## Week 4D · Decision-weighted SFT

The [first-decision audit](sft-decision.md) located excess checks on the
exact supervised prefixes. The [4D.0 protocol](decision-sft.md) fixes two
48-update continuations from Full 238. The control keeps every target at
unit weight. The second arm raises only the first discretionary tool-name
token to weight 10. Check the [public plan](data/decision-sft-plan.json)
with `PYTHONPATH=src python scripts/plan_decision_sft.py`. The
[4D.1 trainer](decision-sft.md#week-4d1-local-trainer) provides a CPU
audit, a synthetic two-arm run and separate CUDA entry points.

The [Dev comparison](decision-evaluation.md) ended on **HOLD**. At 1%
risk the weighted model checked 240/349 histories, compared with 261 for
the control and 195 for Full 238. Its continuous response improved, but
low-risk checking, the greedy gap and deployment utility missed their
thresholds. Training is complete. The [Week 5 handoff](decision-evaluation.md#week-4d5-decision-and-week-5-handoff)
keeps Full 238 as primary and retains the original five policies.

## Week 5.0 · Final ID evaluation

The [five-policy runner](final-evaluation.md) verifies the [public plan](data/id-test-plan.json)
and uses the same Standard AB configuration across the four HF models.
It separates synthetic rehearsals, full Test collection and offline replay.
The primary comparison always includes paired GRPO step 3 minus Full 238.

## Week 5.2 · Final ID results

On the [held-out ID comparison](id-test.md), Paired GRPO solved 126 more
tasks than Full. Of those gains, 116 were on matched triplets and 10 were
on deployment tasks. Mean deployment tool cost increased by 12.8%.
The utility difference was −0.0028 [−0.0119, +0.0080]. The original
Full 238 remains the primary model. [Verify the aggregates on CPU](id-test.md#reproduce-the-results).

## Evaluation protocol

Use the [frozen Standard AB setup](../configs/qwen3-4b-ab.json) and [protocol](agents.md#evaluation-protocol) for formal base, SFT and GRPO evaluations. Hold pagination guidance, clarified tools, thinking off, temperature 0, seed 42, 512 tokens per turn, 4,096 generated tokens per episode, 20 calls, a repeat limit of three, two format retries and the cost coefficient of 0.5 fixed. Log each model revision and each cohort's own selection digest. The config records the original Pilot IDs through a digest. Later cohorts retain their own IDs.

| Measure | Comparison and interpretation |
|---|---|
| Primary utility U | Mean terminal reward including failures over **only** the risk-sampled tasks. Use 120 for compact Dev-200, 450 for the original remaining-Dev study and 1,000 for final ID Test. Report actual fault counts. |
| Adaptive+ utility gap | U(Adaptive+) − U(model) on identical tasks. Smaller is better. Negative means the model wins. Adaptive+ is a rule, so reserve theoretical regret for [E0](e0.md). |
| GRPO increment | U(GRPO) − U(its starting SFT checkpoint) on identical tasks. Positive indicates an improvement over SFT. |
| Complete triplet success (PDSR) | Fraction of groups where all three tasks succeed. Keep normal, recovery and evidence-backed refusal results visible. |
| Refusal quality | Valid refusal recall over unavailable cases and any refusal over answerable cases. Report both numerators and denominators. |
| Primary GRPO behavior | On matched, anomaly-free prefixes where a choice is affordable, vary only displayed risk. Compare the fraction obtaining extra evidence at 80% minus 1% and report the full curve. Hold records, page shape, prices, operation and budget fixed. |
| Pagination sensitivity | For matched billing, report backup receipt rate at 50 minus 100 rows per page, its magnitude and the 150-row control. Report normal success, recovery, PDSR and cost alongside the rate. |

Extra evidence means a successful independent count, primary freshness receipt or backup page. Report attempts and the three receipt categories separately. The existing `verification_rate` requires both count and primary freshness. A flat curve can indicate always checking or never checking. Varying the displayed risk on fixed records is a diagnostic, excluded from calibrated utility.

Compare checkpoint differences with paired 95% percentile intervals using 1,000 bootstrap draws and seed 42. Resample within track, preserve whole triplets and use the same draws across policies. Pilot helped select AB. Keep it separate from the remaining 800 Dev tasks. Never use Test or OOD for model selection. The [OOD set](benchmark.md) tests 300 triplets with changed prices and wording in the same domain.

### Limits

These results cover a single simulated retail domain. The risk-by-pagination interaction remains untested. Page shape can change observations and context length even at matched cost. Full increased its check rate by 43.0 percentage points on the compact Dev risk intervention. On 797 eligible ID Test histories, the greedy gap was 46.2 points for Full and 11.9 for Paired GRPO. Repeated training runs would be needed to estimate variation across seeds.

## Reproduce the public figures

With the [plot extra installed](../README.md#try-it-locally), run from the repository root. No GPU or private episode archives are needed.

```bash
python scripts/plot_results.py
python scripts/plot_grpo_short.py
python scripts/plot_grpo_paired.py
python scripts/plot_sft_decision.py
python scripts/plot_decision_sft.py
python scripts/plot_id_test.py
```

The [ID Test figure](images/id_test.png) uses the [verified five-policy results](data/id-test-results.json). Run `python scripts/audit_id_test.py --tables` for the paired comparisons.

The [Full 238 diagnosis](sft-decision.md) and [continuation comparison](decision-evaluation.md#reproduce-the-public-results) use separate public aggregates. Run `PYTHONPATH=src python scripts/audit_decision_sft.py --tables` to reproduce the latter tables and check the admission decision.

The [short-run figure](../scripts/plot_grpo_short.py) reads the [short-run audit](data/grpo-short-audit.json). The [paired figure](../scripts/plot_grpo_paired.py) reads the [three-update audit](data/grpo-paired-audit.json). The [baseline plotting script](../scripts/plot_results.py) reads the [remaining Dev](data/matched-remaining.json), [model comparison](data/strong-reference.json) and [teacher selection](data/teacher-selection.json) reports. Use `--out artifacts/figures` for a separate copy. The [teacher audit](teacher-selection.md#reproduction) can regenerate both Train reports from scratch. Regenerating the model aggregates requires the saved local inference archives or new model runs.
