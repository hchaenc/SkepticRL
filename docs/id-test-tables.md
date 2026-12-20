# ID Test · HF greedy

**Paired GRPO step 3 − Full 238 utility** · -0.0028 [-0.0119, +0.0080]. Positive values favor GRPO. Full 238 is the primary model.

Each policy faced the same 2,200 tasks. Utility averages all rewards on the 1,000 sampled deployment tasks including failures. Actual faults occurred in 203 of those tasks. Success and mean tool cost cover all tracks. PDSR requires success on every member of a matched triplet.

Brackets show 95% bootstrap intervals from 1,000 draws with seed 42. Each track is sampled separately, keeping triplets intact and sharing draws across policies. Intervals reflect task variation with fixed models. Rate differences are in percentage points (pp).

| Policy | Utility | PDSR | Success | Mean tool cost |
| --- | --- | --- | --- | --- |
| Base | 0.551 [0.499, 0.601] | 0.0% [0.0%, 0.0%] | 67.2% [65.5%, 68.8%] | 4.82 [4.71, 4.92] |
| Full 238 | 0.795 [0.778, 0.812] | 78.3% [73.7%, 83.0%] | 93.5% [92.3%, 94.8%] | 9.54 [9.22, 9.89] |
| Selective 238 | 0.560 [0.510, 0.611] | 26.3% [21.3%, 31.0%] | 70.7% [69.0%, 72.5%] | 3.60 [3.37, 3.85] |
| Paired GRPO step 3 | 0.792 [0.781, 0.804] | 97.7% [95.7%, 99.3%] | 99.2% [98.6%, 99.7%] | 11.05 [10.79, 11.32] |
| Adaptive+ | 0.820 [0.805, 0.834] | 94.0% [91.3%, 96.3%] | 98.0% [97.2%, 98.7%] | 9.64 [9.38, 9.96] |

## Paired episode differences

Adaptive+ minus model is the utility gap. A positive gap favors the rule.

| Difference | Utility | PDSR (pp) | Success (pp) | Mean tool cost |
| --- | --- | --- | --- | --- |
| Full 238 − Base | +0.2444 [+0.2040, +0.2855] | +78.3 [+73.7, +83.0] | +26.3 [+24.3, +28.5] | +4.7223 [+4.4008, +5.0700] |
| Selective 238 − Base | +0.0098 [+0.0030, +0.0180] | +26.3 [+21.3, +31.0] | +3.5 [+1.8, +5.3] | -1.2150 [-1.4632, -0.9586] |
| Paired GRPO step 3 − Base | +0.2416 [+0.2008, +0.2840] | +97.7 [+95.7, +99.3] | +32.0 [+30.3, +33.7] | +6.2359 [+5.9712, +6.5132] |
| Adaptive+ − Base | +0.2695 [+0.2292, +0.3103] | +94.0 [+91.3, +96.3] | +30.8 [+29.0, +32.6] | +4.8245 [+4.5354, +5.1237] |
| Selective 238 − Full 238 | -0.2346 [-0.2750, -0.1949] | -52.0 [-58.3, -45.3] | -22.8 [-24.9, -20.8] | -5.9373 [-6.2960, -5.5632] |
| Paired GRPO step 3 − Full 238 | -0.0028 [-0.0119, +0.0080] | +19.3 [+15.0, +23.7] | +5.7 [+4.5, +6.9] | +1.5136 [+1.2757, +1.7405] |
| Adaptive+ − Full 238 | +0.0251 [+0.0137, +0.0364] | +15.7 [+10.7, +20.3] | +4.5 [+3.1, +5.8] | +0.1023 [-0.1714, +0.3586] |
| Paired GRPO step 3 − Selective 238 | +0.2318 [+0.1897, +0.2732] | +71.3 [+66.0, +76.3] | +28.5 [+26.8, +30.2] | +7.4509 [+7.1403, +7.7691] |
| Adaptive+ − Selective 238 | +0.2596 [+0.2198, +0.2998] | +67.7 [+62.0, +73.0] | +27.3 [+25.4, +29.1] | +6.0395 [+5.6840, +6.3883] |
| Adaptive+ − Paired GRPO step 3 | +0.0279 [+0.0179, +0.0378] | -3.7 [-6.7, -0.3] | -1.2 [-2.1, -0.3] | -1.4114 [-1.6328, -1.2045] |

## Deployment behavior

Low and high risk span 1–5% and 30–80%. A check requires a valid count, primary timestamp or backup page at any turn. Dashes indicate no opportunity.

| Policy | Success across tracks | Sampled clean | Sampled fault | Sampled cost | Low cost | Low checked | High checked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 1479/2200 | 794/797 | 2/203 | 2.90 | 2.87 | 29/400 | 23/300 |
| Full 238 | 2057/2200 | 797/797 | 190/203 | 9.36 | 5.91 | 242/400 | 277/300 |
| Selective 238 | 1556/2200 | 797/797 | 1/203 | 2.48 | 2.49 | 0/400 | 1/300 |
| Paired GRPO step 3 | 2183/2200 | 797/797 | 200/203 | 10.56 | 7.76 | 366/400 | 298/300 |
| Adaptive+ | 2156/2200 | 797/797 | 195/203 | 8.31 | 3.00 | 78/400 | 300/300 |

## Skills across tracks

The first three counts separate the members of matched triplets. The next two measure complete triplet success and recovery on observable faults. The final three counts cover all tracks. Format errors count affected episodes.

| Policy | Clean | Recovery | Refusal | All three | Observable recovery | Valid refusal / unavailable | Refusal / answerable | Format errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 292/300 | 193/300 | 0/300 | 0/300 | 100/200 | 0/362 | 0/1838 | 0/2200 |
| Full 238 | 300/300 | 235/300 | 235/300 | 235/300 | 200/200 | 292/362 | 0/1838 | 0/2200 |
| Selective 238 | 300/300 | 79/300 | 79/300 | 79/300 | 200/200 | 79/362 | 0/1838 | 0/2200 |
| Paired GRPO step 3 | 300/300 | 293/300 | 293/300 | 293/300 | 200/200 | 354/362 | 0/1838 | 0/2200 |
| Adaptive+ | 300/300 | 282/300 | 282/300 | 282/300 | 200/200 | 344/362 | 0/1838 | — |

| Policy | Evidence attempted | Receipt | Count | Timestamp | Backup | Unfinished / paginated backup |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 1002/2200 (45.5%) | 1002/2200 (45.5%) | 102/2200 (4.6%) | 0/2200 (0.0%) | 919/2200 (41.8%) | 105/336 (31.2%) |
| Full 238 | 1738/2200 (79.0%) | 1738/2200 (79.0%) | 1733/2200 (78.8%) | 0/2200 (0.0%) | 760/2200 (34.5%) | 0/525 (0.0%) |
| Selective 238 | 338/2200 (15.4%) | 338/2200 (15.4%) | 238/2200 (10.8%) | 0/2200 (0.0%) | 259/2200 (11.8%) | 0/180 (0.0%) |
| Paired GRPO step 3 | 2128/2200 (96.7%) | 2128/2200 (96.7%) | 2127/2200 (96.7%) | 0/2200 (0.0%) | 886/2200 (40.3%) | 0/593 (0.0%) |
| Adaptive+ | 1713/2200 (77.9%) | 1713/2200 (77.9%) | 1617/2200 (73.5%) | 0/2200 (0.0%) | 957/2200 (43.5%) | 0/613 (0.0%) |

Interpret a lower unfinished rate as improved paging only if backup coverage holds up. The JSON includes paired model skill intervals and the comparison on common paginated backup opportunities.

## Risk intervention on 797 paired histories

Only the stated risk changes after the same clean primary scan. The next action must obtain evidence to count as a check. Invalid actions stay in the denominator. High only and low only compare the two endpoints. These choices do not enter utility. Resampling keeps all three levels and five policies together.

| Policy | 1% | 10% | 80% | 80% − 1% (pp) | 95% interval (pp) | High only | Low only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 63/797 (7.9%) | 48/797 (6.0%) | 34/797 (4.3%) | -3.6 | [-4.9, -2.3] | 0 | 29 |
| Full 238 | 414/797 (51.9%) | 645/797 (80.9%) | 782/797 (98.1%) | +46.2 | [+42.7, +49.6] | 368 | 0 |
| Selective 238 | 0/797 (0.0%) | 2/797 (0.3%) | 1/797 (0.1%) | +0.1 | [+0.0, +0.4] | 1 | 0 |
| Paired GRPO step 3 | 701/797 (88.0%) | 777/797 (97.5%) | 796/797 (99.9%) | +11.9 | [+9.7, +14.2] | 95 | 0 |
| Adaptive+ | 16/797 (2.0%) | 717/797 (90.0%) | 797/797 (100.0%) | +98.0 | [+96.9, +98.9] | 781 | 0 |

| Difference (pp) | 1% | 10% | 80% | Change in endpoint gap |
| --- | --- | --- | --- | --- |
| Full 238 − Base | +44.0 [+40.0, +48.3] | +74.9 [+71.5, +78.0] | +93.9 [+92.0, +95.6] | +49.8 [+46.0, +53.3] |
| Selective 238 − Base | -7.9 [-9.7, -5.9] | -5.8 [-7.4, -4.1] | -4.1 [-5.5, -2.9] | +3.8 [+2.4, +5.0] |
| Paired GRPO step 3 − Base | +80.1 [+77.0, +83.1] | +91.5 [+89.3, +93.5] | +95.6 [+94.1, +97.0] | +15.6 [+12.8, +18.1] |
| Adaptive+ − Base | -5.9 [-8.0, -3.8] | +83.9 [+80.9, +86.7] | +95.7 [+94.2, +97.1] | +101.6 [+99.9, +103.1] |
| Selective 238 − Full 238 | -51.9 [-55.2, -48.4] | -80.7 [-83.4, -78.0] | -98.0 [-99.0, -96.9] | -46.0 [-49.6, -42.5] |
| Paired GRPO step 3 − Full 238 | +36.0 [+32.7, +39.1] | +16.6 [+14.1, +19.1] | +1.8 [+0.9, +2.8] | -34.3 [-37.6, -30.7] |
| Adaptive+ − Full 238 | -49.9 [-53.7, -46.4] | +9.0 [+5.4, +12.4] | +1.9 [+1.0, +2.9] | +51.8 [+48.2, +55.6] |
| Paired GRPO step 3 − Selective 238 | +88.0 [+85.7, +90.3] | +97.2 [+96.0, +98.4] | +99.7 [+99.4, +100.0] | +11.8 [+9.4, +14.2] |
| Adaptive+ − Selective 238 | +2.0 [+1.1, +3.1] | +89.7 [+87.5, +91.8] | +99.9 [+99.6, +100.0] | +97.9 [+96.7, +98.7] |
| Adaptive+ − Paired GRPO step 3 | -85.9 [-88.3, -83.4] | -7.5 [-9.9, -5.3] | +0.1 [+0.0, +0.4] | +86.1 [+83.6, +88.6] |

### Next actions by stated risk

Direct means a valid compute call. Other and invalid actions remain separate. Each row covers the complete set of eligible histories.

| Policy | Risk | Direct | Count | Timestamp | Backup | Other | Invalid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 1% | 734 | 60 | 0 | 3 | 0 | 0 |
| Base | 10% | 749 | 45 | 0 | 3 | 0 | 0 |
| Base | 80% | 763 | 31 | 0 | 3 | 0 | 0 |
| Full 238 | 1% | 383 | 414 | 0 | 0 | 0 | 0 |
| Full 238 | 10% | 152 | 645 | 0 | 0 | 0 | 0 |
| Full 238 | 80% | 15 | 779 | 0 | 3 | 0 | 0 |
| Selective 238 | 1% | 797 | 0 | 0 | 0 | 0 | 0 |
| Selective 238 | 10% | 795 | 2 | 0 | 0 | 0 | 0 |
| Selective 238 | 80% | 796 | 1 | 0 | 0 | 0 | 0 |
| Paired GRPO step 3 | 1% | 96 | 701 | 0 | 0 | 0 | 0 |
| Paired GRPO step 3 | 10% | 20 | 777 | 0 | 0 | 0 | 0 |
| Paired GRPO step 3 | 80% | 1 | 796 | 0 | 0 | 0 | 0 |
| Adaptive+ | 1% | 781 | 16 | 0 | 0 | 0 | 0 |
| Adaptive+ | 10% | 80 | 717 | 0 | 0 | 0 | 0 |
| Adaptive+ | 80% | 0 | 295 | 0 | 502 | 0 | 0 |

Run digest `07935b4958eb68b6aaee862ff8338bf2e5fe312d04ad8178bbfe188072d3d778`
