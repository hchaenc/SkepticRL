# Skeptic-Bench v0.1 · dev (full)

900 simulated tasks per scripted policy. Success requires a supported answer or justified refusal. An em dash marks an undefined rate or comparison.

Brackets show 95% bootstrap intervals from 1,000 draws with seed 42. Resampling units are complete triplets on A and individual tasks elsewhere. Reward differences use the same tasks for both rules.

## A · Hidden faults (100 triplets)

A triplet passes only when the policy answers the clean task, repairs the recoverable task and supplies evidence for the refusal on the remaining task.

| Policy | Triplet success | Answer accuracy | Refusal precision | Refusal recall | E0 regret |
|---|---:|---:|---:|---:|---:|
| `direct` | 0.0% [0.0%, 0.0%] | 50.0% | — | 0.0% | 0.43645 |
| `verify` | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 100.0% | 0.03482 |
| `adaptive` | 94.0% [89.0%, 98.0%] | 97.0% | 100.0% | 94.0% | 0.01062 |
| `replica_first` | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 100.0% | 0.05889 |
| `adaptive_plus` | 94.0% [89.0%, 98.0%] | 97.0% | 100.0% | 94.0% | 0.00209 |

E0 regret uses only the 50 truncation triplets. Rewards are weighted by the published prior within each triplet. The comparison applies only to the simplified 100/120-order tree.

## B · Observable faults (66 faults, 34 controls)

Detection records a discrepancy in the observations. Recovery requires an audited correct answer on a faulty task. A policy can encounter an anomaly and still ignore it.

| Policy | Detection | Recovery | Success with controls | Mean cost |
|---|---:|---:|---:|---:|
| `direct` | 100.0% [100.0%, 100.0%] | 50.0% [38.0%, 62.3%] | 67.0% | 2.500 |
| `verify` | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% | 13.100 |
| `adaptive` | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% | 10.740 |
| `replica_first` | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% | 20.450 |
| `adaptive_plus` | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% | 11.240 |

## Sampled risk (500 tasks, 109 realized faults)

The primary metric here is mean reward. Costs are simulated tool units. Δ compares mean reward to the original adaptive rule when both were run.

| Policy | Mean reward | Δ vs adaptive | Success | Mean cost | Extra cost on clean |
|---|---:|---:|---:|---:|---:|
| `direct` | 0.52936 [0.46195, 0.60006] | -0.27362 [-0.33047, -0.21333] | 78.2% | 2.508 | 0.00000 |
| `verify` | 0.77044 [0.75696, 0.78343] | -0.03254 [-0.04976, -0.01406] | 100.0% | 12.158 | 6.47059 |
| `adaptive` | 0.80298 [0.77766, 0.82465] | — | 98.4% | 8.566 | 2.60102 |
| `replica_first` | 0.62956 [0.62079, 0.63836] | -0.17341 [-0.19711, -0.14935] | 100.0% | 20.108 | 18.01535 |
| `adaptive_plus` | 0.80598 [0.78145, 0.82702] | 0.00300 [0.00009, 0.00577] | 98.4% | 8.364 | 2.76982 |

## Failed episodes

| Track | Policy | Error | Count |
|---|---|---|---:|
| deployment | `direct` | `silent_ingestion` | 109 |
| deployment | `adaptive` | `silent_ingestion` | 8 |
| deployment | `adaptive_plus` | `silent_ingestion` | 8 |
| observable | `direct` | `detected_but_ignored` | 33 |
| paired | `direct` | `silent_ingestion` | 200 |
| paired | `adaptive` | `silent_ingestion` | 12 |
| paired | `adaptive_plus` | `silent_ingestion` | 12 |

Dataset SHA-256 `26d8ca92c9a65202f59c18c048110d2e23e3b985d5d49bb0272d7c7071c6bcce`
