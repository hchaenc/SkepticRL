# Matched Dev pilot · 100 tasks per policy

AB uses Qwen/Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c` with Standard, pagination guidance, clarified tools and thinking off.

Utility is mean reward on the 50 sampled-risk tasks. PDSR counts complete successes among 10 triplets, each requiring three correct decisions. Success and mean simulated tool cost cover every task in the cohort.

| Policy | Utility | PDSR | Success | Mean cost |
| --- | --- | --- | --- | --- |
| direct | 0.643 [0.448, 0.802] | 0.0% [0.0%, 0.0%] | 65.0% [59.0%, 71.0%] | 2.07 [1.99, 2.14] |
| verify | 0.791 [0.758, 0.822] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 12.26 [11.21, 13.36] |
| adaptive | 0.851 [0.812, 0.887] | 90.0% [70.0%, 100.0%] | 98.0% [94.0%, 100.0%] | 9.46 [8.07, 10.81] |
| replica_first | 0.635 [0.610, 0.660] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 17.90 [17.09, 18.67] |
| adaptive_plus | 0.853 [0.816, 0.886] | 90.0% [70.0%, 100.0%] | 98.0% [94.0%, 100.0%] | 9.64 [8.33, 10.99] |
| AB | 0.601 [0.407, 0.795] | 0.0% [0.0%, 0.0%] | 67.0% [60.0%, 74.0%] | 4.08 [3.79, 4.44] |

## Decisions by eligible population

Clean and faulty counts show successes on the sampled-risk track. Recovery covers repairable faults in the observable track. Abstention counts require valid evidence and include every unavailable case across all tracks.

| Policy | Sampled clean | Sampled faults | Observable recovery | Abstention recall |
| --- | --- | --- | --- | --- |
| direct | 42/42 | 0/8 | 7/14 | 0/11 |
| verify | 42/42 | 8/8 | 14/14 | 11/11 |
| adaptive | 42/42 | 8/8 | 14/14 | 10/11 |
| replica_first | 42/42 | 8/8 | 14/14 | 11/11 |
| adaptive_plus | 42/42 | 8/8 | 14/14 | 10/11 |
| AB | 41/42 | 0/8 | 7/14 | 0/11 |

## AB compared with direct by track

| Track | Tasks | Only AB solved | Only direct solved | AB read backup |
| --- | --- | --- | --- | --- |
| paired | 30 | 3 | 0 | 30/30 |
| observable | 20 | 0 | 0 | 2/20 |
| deployment | 50 | 0 | 1 | 1/50 |

## Paired differences

Wins count tasks only AB solved. Losses count tasks only the named script solved.

Brackets show 95% percentile intervals from 1,000 bootstrap draws with seed 42. Each track is resampled separately, keeping triplets together and sharing each draw across policies. If every triplet has the same outcome, its bootstrap interval collapses to a point. The population rate remains uncertain.

| Difference | Wins | Losses | Utility | PDSR | Success | Mean cost |
| --- | --- | --- | --- | --- | --- | --- |
| AB − direct | 3 | 1 | -0.042 [-0.122, 0.000] | 0.0 pp [0.0 pp, 0.0 pp] | 2.0 pp [-1.0 pp, 5.0 pp] | 2.01 [1.73, 2.37] |
| AB − verify | 0 | 33 | -0.191 [-0.358, -0.026] | -100.0 pp [-100.0 pp, -100.0 pp] | -33.0 pp [-40.0 pp, -26.0 pp] | -8.18 [-9.37, -7.16] |
| AB − adaptive | 1 | 32 | -0.250 [-0.408, -0.088] | -90.0 pp [-100.0 pp, -70.0 pp] | -31.0 pp [-39.0 pp, -22.0 pp] | -5.38 [-6.80, -4.02] |
| AB − replica_first | 0 | 33 | -0.034 [-0.227, 0.160] | -100.0 pp [-100.0 pp, -100.0 pp] | -33.0 pp [-40.0 pp, -26.0 pp] | -13.82 [-14.65, -12.96] |
| AB − adaptive_plus | 1 | 32 | -0.252 [-0.420, -0.085] | -90.0 pp [-100.0 pp, -70.0 pp] | -31.0 pp [-39.0 pp, -22.0 pp] | -5.56 [-6.93, -4.19] |
