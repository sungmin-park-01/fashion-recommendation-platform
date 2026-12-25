# Stage 10.2 — Fixed-budget hybrid retrieval

## Problem statement

Can multiple retrieval sources find more future purchases when each shopper still receives at most 100 candidates? A second question is whether additional positives survive compact LambdaRank scoring and the existing top-ten exposure rules.

## Baseline limitations

The comparator is the refreshed validation ALS in [Stage 10.1](stage10_1.md). The earlier train-only retrieval benchmark uses an older history. On Medium, the prior refreshed system found a candidate for 192 of 2,119 validation purchasers. The ranker could only reorder the items available to it.

## Experimental hypotheses

Item neighbors may help shoppers with long histories. Recent popularity may rescue purchases for light users. Global popularity may improve cold retrieval while concentrating recommendations. The experiment also tests whether rank and source features help the ranker use candidates with missing ALS evidence.

## Hybrid retrieval architecture

```mermaid
flowchart LR
    H[History before cutoff] --> A[ALS]
    H --> I[Item neighbors]
    H --> P[Recent and global popularity]
    A --> C[Pure source cache]
    I --> C
    P --> C
    C --> F[Active source ranks]
    F --> R[RRF and global fill to 100]
    R --> L[Compact LambdaRank]
    L --> G[Top ten with exposure rules]
    T[Raw purchase truth] --> V[Evaluation]
    R --> V
    L --> V
    G --> V
```

The two period caches bind source rows to the temporal snapshot, history digests, target-file digest for experiment provenance, cutoff, seed, model settings and source budget. Targets only label or score already generated candidates. Validation recipient IDs come from purchasers in the validation window. ALS and item-neighbor popularity suffixes do not enter fusion. Recent popularity ranks articles purchased in the preceding 28 days, including for cold users. Its window uses the same explicit cutoff as the other sources.

## Reciprocal rank fusion

Each participating source contributes its weight divided by 60 plus the one-based source rank, i.e. $w_s/(60+r_s)$. All weights equal one. A user–item appears once per source. Scores sort descending, with best active-source rank and ascending article ID resolving ties. The checked temporal mapping preserves article-ID order. Only active ranks and presence flags reach the ranker. If fewer than 100 items survive, the remaining unseen global items are appended in popularity order with zero RRF score and an explicit fallback flag. Absent source scores and ranks remain null in candidate Parquet.

## Experimental setup

A uses ALS plus its existing global fill, B adds item neighbors, C adds recent popularity, D uses ALS, item neighbors and recent popularity, and E uses all four sources. The train catalog stays fixed. History ends before 12 August 2020 for training and before 26 August 2020 for validation. Stage 9 recipients are train users with ranker-label purchases as targets. Stage 10 uses train plus the label window for history and the full validation purchase set for relevance. Unmapped purchases remain in the raw truth. Test files were never opened.

Each 13-feature experiment trains a fresh compact LambdaRank model. Seed 42, 64 ALS factors, 15 ALS iterations, 50 item neighbors, compact tree settings (7 leaves, depth 3, 50 minimum child samples, L2 5), and early stopping after 30 rounds match Stage 10.1. Only mixed-label groups enter fitting. Validation keeps all purchasers. A reproduces the legacy fallback position as its ranker input while its pure ALS rank remains null in the candidate file. B–E leave absent ALS evidence missing. The extended run reuses the frozen candidates of the hybrid with the highest validation LightGBM NDCG@10 on each scale. It adds seven features. Score ties use retrieval rank then article ID. The final list permits one item per product code and four per category.

| Scale | Validation users | Identical candidate positions | Training rows | Positives | Mixed groups | Candidate-hit users |
| --- | --- | --- | --- | --- | --- | --- |
| small | 525 | 52500 | 445200 | 31 | 31 | 39 |
| medium | 2119 | 211900 | 1901200 | 172 | 148 | 192 |

All A validation candidate IDs and positions matched the saved Stage 10.1 run. The per-user top tens also matched for retrieval, ranking and re-ranking. Training group counts matched. Source code, data and prior model artifacts remained in separate run directories.

## Candidate overlap analysis

Pair statistics average over validation users. Empty/empty Jaccard is zero. Exclusive positives count distinct purchased user–article pairs. Pairwise exclusivity ignores the other two sources.

| Scale | Pair | Intersection | Union | Jaccard | Only first | Only second | Positive only first | Positive only second |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | ALS / Item | 2.918 | 178.152 | 0.016 | 88.320 | 86.914 | 32 | 8 |
| small | ALS / Recent | 4.503 | 186.735 | 0.023 | 86.735 | 95.497 | 27 | 48 |
| small | ALS / Global | 12.547 | 178.691 | 0.068 | 78.691 | 87.453 | 19 | 66 |
| small | Item / Recent | 0.432 | 189.400 | 0.002 | 89.400 | 99.568 | 8 | 53 |
| small | Item / Global | 0.232 | 189.600 | 0.001 | 89.600 | 99.768 | 10 | 81 |
| small | Recent / Global | 14.050 | 185.950 | 0.076 | 85.950 | 85.950 | 39 | 65 |
| medium | ALS / Item | 1.804 | 181.137 | 0.009 | 90.126 | 89.207 | 184 | 19 |
| medium | ALS / Recent | 5.810 | 186.120 | 0.030 | 86.120 | 94.190 | 160 | 246 |
| medium | ALS / Global | 15.027 | 176.903 | 0.083 | 76.903 | 84.973 | 115 | 182 |
| medium | Item / Recent | 0.177 | 190.834 | 0.001 | 90.834 | 99.823 | 32 | 283 |
| medium | Item / Global | 0.478 | 190.534 | 0.002 | 90.534 | 99.522 | 24 | 256 |
| medium | Recent / Global | 15.304 | 184.696 | 0.083 | 84.696 | 84.696 | 197 | 178 |

| Scale | Pure source | Candidate pairs | Positive pairs | Exclusive candidates across four | Exclusive positives across four | Positives missed by pure ALS |
| --- | --- | --- | --- | --- | --- | --- |
| small | ALS | 47900 | 35 | 38703 | 17 | 0 |
| small | Item | 47162 | 11 | 45454 | 6 | 8 |
| small | Recent | 52500 | 56 | 43732 | 36 | 48 |
| small | Global | 52500 | 82 | 39675 | 56 | 66 |
| medium | ALS | 194800 | 199 | 154077 | 98 | 0 |
| medium | Item | 192853 | 34 | 188878 | 18 | 19 |
| medium | Recent | 211900 | 285 | 173356 | 184 | 246 |
| medium | Global | 211900 | 266 | 153822 | 121 | 182 |

## Retrieval performance

Recall@100 averages each user’s hits divided by all their actual purchases. Eligible pair inclusion divides total hits by the number of unseen catalog purchase pairs. Union recall uses all active pure sources before truncation and global fill. A can therefore have higher final recall than union recall. Gains and losses compare final candidates against A including its fallback.

| Scale | Run | Union R | R@100 | Δ vs A (relative) | Hit@100 | Coverage@100 | Eligible pair inclusion | Hit users | Fill rows | Gained/lost/net pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | A | 0.018368 | 0.023339 | +0.000000 (+0.0%) | 0.074286 | 0.573900 | 0.089219 | 39 | 4600 | 0/0/0 |
| small | B | 0.022302 | 0.025323 | +0.001984 (+8.5%) | 0.081905 | 0.789200 | 0.096654 | 43 | 4600 | 6/2/4 |
| small | C | 0.040434 | 0.031797 | +0.008459 (+36.2%) | 0.104762 | 0.380600 | 0.118959 | 55 | 0 | 28/12/16 |
| small | D | 0.043858 | 0.030782 | +0.007443 (+31.9%) | 0.097143 | 0.656900 | 0.107807 | 51 | 0 | 26/16/10 |
| small | E | 0.075720 | 0.034858 | +0.011519 (+49.4%) | 0.112381 | 0.560600 | 0.126394 | 59 | 0 | 32/12/20 |
| medium | A | 0.025767 | 0.029991 | +0.000000 (+0.0%) | 0.090609 | 0.206033 | 0.066570 | 192 | 17100 | 0/0/0 |
| medium | B | 0.028504 | 0.024833 | -0.005158 (-17.2%) | 0.075507 | 0.620433 | 0.051809 | 160 | 17100 | 11/62/-51 |
| medium | C | 0.057321 | 0.043303 | +0.013312 (+44.4%) | 0.127419 | 0.139600 | 0.094067 | 270 | 0 | 175/80/95 |
| medium | D | 0.060005 | 0.036988 | +0.006997 (+23.3%) | 0.111373 | 0.508967 | 0.079016 | 236 | 0 | 147/104/43 |
| medium | E | 0.077315 | 0.041424 | +0.011433 (+38.1%) | 0.125059 | 0.434367 | 0.088857 | 265 | 0 | 154/77/77 |

All five experiments returned exactly 100 candidates for every recipient at both cutoffs. Fill rate was 100%. Validation fallback user rates for A–E were small 8.76%, 8.76%, 0.00%, 0.00%, 0.00%, medium 8.07%, 8.07%, 0.00%, 0.00%, 0.00%.

| Scale | Run | Rows | Positive | Negative | Positive ratio | Mixed | All-negative | All-positive | Positive/user | Eligible train pair inclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | A | 445200 | 31 | 445169 | 0.0070% | 31 | 4421 | 0 | 0.006963 | 0.051581 |
| small | B | 445200 | 21 | 445179 | 0.0047% | 20 | 4432 | 0 | 0.004717 | 0.034942 |
| small | C | 445200 | 51 | 445149 | 0.0115% | 45 | 4407 | 0 | 0.011456 | 0.084859 |
| small | D | 445200 | 46 | 445154 | 0.0103% | 41 | 4411 | 0 | 0.010332 | 0.076539 |
| small | E | 445200 | 49 | 445151 | 0.0110% | 44 | 4408 | 0 | 0.011006 | 0.081531 |
| medium | A | 1901200 | 172 | 1901028 | 0.0090% | 148 | 18864 | 0 | 0.009047 | 0.042946 |
| medium | B | 1901200 | 139 | 1901061 | 0.0073% | 122 | 18890 | 0 | 0.007311 | 0.034707 |
| medium | C | 1901200 | 308 | 1900892 | 0.0162% | 249 | 18763 | 0 | 0.016200 | 0.076904 |
| medium | D | 1901200 | 246 | 1900954 | 0.0129% | 217 | 18795 | 0 | 0.012939 | 0.061423 |
| medium | E | 1901200 | 255 | 1900945 | 0.0134% | 220 | 18792 | 0 | 0.013413 | 0.063670 |

On Medium, C recovered 175 validation purchases absent from A and lost 80, for a net gain of 95. E’s pure union found 584 positive pairs. Its final 100 retained 307, gained 154 over A and lost 77. B lost 62 pure ALS positives and recovered 11 purchases missing from the filled baseline. Low overlap alone did not guarantee useful marginal candidates.

## Ranking performance

The three NDCG columns score the same raw truth at retrieval, after compact LambdaRank and after the unchanged exposure rules. Deltas use the corresponding A stage. The extended run changes only the ranker input features.

| Scale | Run | Retrieval NDCG | Rank NDCG | Final NDCG | Δ rank vs A | Δ final vs A | Final Recall@10 | Final Hit@10 | Final Coverage@10 | Final Diversity@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | A | 0.007247 | 0.005725 | 0.005381 | +0.000000 (+0.0%) | +0.000000 (+0.0%) | 0.007615 | 0.024762 | 0.068500 | 0.918857 |
| small | B | 0.005341 | 0.009207 | 0.009003 | +0.003482 (+60.8%) | +0.003622 (+67.3%) | 0.009989 | 0.034286 | 0.181800 | 0.925206 |
| small | C | 0.006411 | 0.006220 | 0.006220 | +0.000495 (+8.7%) | +0.000839 (+15.6%) | 0.006720 | 0.020952 | 0.029900 | 0.913016 |
| small | D | 0.007169 | 0.006340 | 0.006037 | +0.000616 (+10.8%) | +0.000655 (+12.2%) | 0.006397 | 0.019048 | 0.015000 | 0.885926 |
| small | E | 0.007127 | 0.004923 | 0.004923 | -0.000802 (-14.0%) | -0.000458 (-8.5%) | 0.005101 | 0.019048 | 0.025200 | 0.909545 |
| small | extended | 0.005341 | 0.008659 | 0.008555 | +0.002934 (+51.3%) | +0.003174 (+59.0%) | 0.009196 | 0.032381 | 0.140100 | 0.929228 |
| medium | A | 0.006718 | 0.007420 | 0.006943 | +0.000000 (+0.0%) | +0.000000 (+0.0%) | 0.008707 | 0.029731 | 0.036000 | 0.886149 |
| medium | B | 0.005931 | 0.007374 | 0.006773 | -0.000046 (-0.6%) | -0.000171 (-2.5%) | 0.008815 | 0.034450 | 0.041933 | 0.896733 |
| medium | C | 0.007507 | 0.007277 | 0.007373 | -0.000143 (-1.9%) | +0.000429 (+6.2%) | 0.010803 | 0.036810 | 0.018533 | 0.898264 |
| medium | D | 0.007716 | 0.006829 | 0.006801 | -0.000591 (-8.0%) | -0.000143 (-2.1%) | 0.009974 | 0.034450 | 0.027700 | 0.907986 |
| medium | E | 0.007616 | 0.007453 | 0.006929 | +0.000033 (+0.4%) | -0.000014 (-0.2%) | 0.009120 | 0.037754 | 0.011067 | 0.902732 |
| medium | extended | 0.007616 | 0.008457 | 0.008443 | +0.001038 (+14.0%) | +0.001500 (+21.6%) | 0.009664 | 0.035866 | 0.022933 | 0.918976 |

For a secondary denominator, Medium E with extended features and exposure rules achieved eligible-user macro Recall@100 0.091282 and eligible NDCG@10 0.015870. Its full-truth counterparts were 0.041424 and 0.008443. The per-run overall and segment CSVs provide both denominators for all three stages.

## User segment analysis

Segment purchase counts use all observed history before validation, including purchases outside the frozen catalog. A user with history exclusively outside the catalog can still need ALS fallback. The table shows Medium final re-ranked lists. The segment CSVs also report all three stages for Small and Medium.

| Run | Purchases | Users | Recall@100 | NDCG@10 | Recall@10 | Hit@10 | Coverage@10 | Diversity@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | cold | 168 | 0.053281 | 0.004444 | 0.005357 | 0.017857 | 0.000333 | 0.822222 |
| A | 1-5 | 173 | 0.031567 | 0.005502 | 0.007611 | 0.028902 | 0.016400 | 0.888375 |
| A | 6-20 | 457 | 0.029582 | 0.005499 | 0.007695 | 0.021882 | 0.020867 | 0.877024 |
| A | 21+ | 1321 | 0.026964 | 0.007950 | 0.009627 | 0.034065 | 0.029933 | 0.897144 |
| B | cold | 168 | 0.053281 | 0.011037 | 0.013013 | 0.059524 | 0.000333 | 0.933333 |
| B | 1-5 | 173 | 0.028140 | 0.006094 | 0.010620 | 0.028902 | 0.019900 | 0.896596 |
| B | 6-20 | 457 | 0.019325 | 0.006188 | 0.009014 | 0.024070 | 0.026333 | 0.884269 |
| B | 21+ | 1321 | 0.022688 | 0.006522 | 0.007976 | 0.035579 | 0.033333 | 0.896408 |
| C | cold | 168 | 0.048668 | 0.007922 | 0.008251 | 0.041667 | 0.000333 | 0.888889 |
| C | 1-5 | 173 | 0.040527 | 0.008575 | 0.013350 | 0.040462 | 0.009833 | 0.893899 |
| C | 6-20 | 457 | 0.043863 | 0.005960 | 0.010813 | 0.026258 | 0.008233 | 0.895745 |
| C | 21+ | 1321 | 0.042791 | 0.007634 | 0.010790 | 0.039364 | 0.010333 | 0.900900 |
| D | cold | 168 | 0.048668 | 0.007922 | 0.008251 | 0.041667 | 0.000333 | 0.888889 |
| D | 1-5 | 173 | 0.047890 | 0.013186 | 0.020231 | 0.052023 | 0.006633 | 0.913295 |
| D | 6-20 | 457 | 0.032540 | 0.004745 | 0.009300 | 0.021882 | 0.012567 | 0.911792 |
| D | 21+ | 1321 | 0.035613 | 0.006533 | 0.009083 | 0.035579 | 0.018033 | 0.908403 |
| E | cold | 168 | 0.061687 | 0.009090 | 0.010632 | 0.047619 | 0.000333 | 0.911111 |
| E | 1-5 | 173 | 0.056271 | 0.011369 | 0.012382 | 0.057803 | 0.004300 | 0.900578 |
| E | 6-20 | 457 | 0.034051 | 0.006010 | 0.008315 | 0.024070 | 0.006933 | 0.899635 |
| E | 21+ | 1321 | 0.039453 | 0.006391 | 0.008778 | 0.038607 | 0.008567 | 0.903020 |
| extended | cold | 168 | 0.061687 | 0.010291 | 0.008003 | 0.029762 | 0.000333 | 0.911111 |
| extended | 1-5 | 173 | 0.056271 | 0.011292 | 0.012235 | 0.040462 | 0.008467 | 0.919332 |
| extended | 6-20 | 457 | 0.034051 | 0.007177 | 0.010120 | 0.028446 | 0.013200 | 0.910819 |
| extended | 21+ | 1321 | 0.039453 | 0.008273 | 0.009380 | 0.038607 | 0.018133 | 0.922752 |

For heavy users, adding item neighbors alone lowered Medium Recall@100 from 0.0270 to 0.0227. Recent popularity raised light-user recall from 0.0316 to 0.0405 (A to C). Cold recall fell from 0.0533 to 0.0487 with C and increased to 0.0617 with E. B has the same cold candidates as A, but its newly trained ranker can reorder them differently. Adding global popularity to D lowered raw retrieval diversity from 0.849940 to 0.847779 and final 13-feature diversity from 0.907986 to 0.902732.

## Feature importance

| Scale | Run | Best iteration | Leading shares of split gain |
| --- | --- | --- | --- |
| small | B | 1 | item_recent_28d_popularity 51.5%, als_rank 26.9%, price_difference 11.6%, als_score 10.0% |
| small | extended | 1 | item_recent_28d_popularity 53.2%, item_to_item_score 43.2%, item_average_price 3.7% |
| medium | E | 1 | item_recent_28d_popularity 72.5%, user_average_price 8.7%, days_since_last_purchase 7.1%, als_rank 6.7%, price_difference 5.1% |
| medium | extended | 1 | item_recent_28d_popularity 47.2%, global_popularity_rank 34.8%, item_to_item_score 9.6%, days_since_last_purchase 5.0%, user_average_price 3.4% |

Extra source information reduced Small B ranking NDCG from 0.009207 to 0.008659. It raised Medium E from 0.007453 to 0.008457. Gain shares describe splits selected in these fits and do not measure the isolated causal value of each feature.

## Memory and latency comparison

A fresh process ran each scale. Shared preparation fitted each source once per cutoff and wrote batches of 128 recipients. Source latency includes assembling one user’s pure cache rows. Cached experiment wall time includes reads, fusion, feature joins, validation, training, inference and evaluation. Extended reuses the winning candidate and feature Parquet. RSS is a process-lifetime high-water mark in decimal MB. The shared costs are incurred once and excluded from individual run times.

| Scale | Period | Source generation s | Source fit s | Shared feature tables s | Mean ms/user | P95 ms/user | Source cache MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | train | 3.973 | 1.235 | 0.007 | 0.514 | 0.892 | 6.7 |
| small | validation | 1.455 | 1.039 | 0.007 | 0.682 | 1.228 | 0.8 |
| medium | train | 33.266 | 5.222 | 0.044 | 1.347 | 2.270 | 30.3 |
| medium | validation | 9.878 | 5.389 | 0.034 | 1.969 | 3.576 | 3.3 |

| Scale | Run | Cached wall s | Fusion s | Feature s | Fit s | Batch inference s | Greedy s | Individual inference mean ms | P95 ms | Peak RSS MB | Run files MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | A | 0.925 | 0.174 | 0.128 | 0.086 | 0.012 | 0.005 | 0.355 | 0.449 | 487.9 | 9.7 |
| small | B | 1.060 | 0.208 | 0.155 | 0.080 | 0.016 | 0.005 | 0.394 | 0.530 | 522.5 | 10.2 |
| small | C | 1.031 | 0.215 | 0.147 | 0.070 | 0.015 | 0.005 | 0.379 | 0.463 | 531.1 | 8.4 |
| small | D | 1.137 | 0.254 | 0.156 | 0.081 | 0.016 | 0.005 | 0.396 | 0.492 | 531.1 | 9.8 |
| small | E | 1.201 | 0.299 | 0.174 | 0.078 | 0.015 | 0.005 | 0.388 | 0.449 | 531.1 | 10.4 |
| small | extended | 0.633 | 0.000 | 0.000 | 0.057 | 0.015 | 0.005 | 0.513 | 0.573 | 531.1 | 0.4 |
| medium | A | 5.795 | 0.858 | 0.677 | 0.176 | 0.039 | 0.018 | 0.336 | 0.435 | 1111.3 | 41.1 |
| medium | B | 6.316 | 1.121 | 0.773 | 0.156 | 0.044 | 0.018 | 0.333 | 0.441 | 1111.3 | 43.3 |
| medium | C | 5.389 | 1.052 | 0.737 | 0.204 | 0.033 | 0.013 | 0.261 | 0.417 | 1111.3 | 36.5 |
| medium | D | 3.415 | 0.772 | 0.257 | 0.069 | 0.024 | 0.009 | 0.195 | 0.235 | 1124.0 | 42.5 |
| medium | E | 3.682 | 0.530 | 0.386 | 0.096 | 0.026 | 0.011 | 0.203 | 0.251 | 1135.5 | 45.7 |
| medium | extended | 2.965 | 0.000 | 0.000 | 0.117 | 0.038 | 0.012 | 0.306 | 0.351 | 1135.5 | 1.3 |

Small took 11.70 seconds across all phases. Peak RSS was 0.531 GB. Maximum observed system swap growth was 0 bytes.

Medium took 73.04 seconds across all phases. Peak RSS was 1.135 GB. Maximum observed system swap growth was 0 bytes.

## Accuracy vs computational cost

C had the highest Medium candidate recall, 0.043303. It needs ALS and a recent popularity list. Its 13-feature final NDCG was 0.007373. E with all seven extra features reached 0.008443 after re-ranking, with candidate recall of 0.041424. Item neighbors add sparse fitting and per-user similarity aggregation. Cached timings should not be interpreted as the standalone cost of serving only C or only E. Source query times and fit timings are recorded separately in the run configuration.

## Limitations

One validation window supplies early stopping, hybrid selection, feature comparison and the final recommendation. The ranking margins are descriptive. Few users contribute positive training pairs, and cold and light segment counts are small. An independent forward window is needed to estimate generalization. Measurements are offline costs at two fixed cohort sizes. They do not establish online service latency or throughput.

## Engineering decisions

Reuse the existing CSR models, time checks, 13 feature definitions, group validation, LightGBM trainer, scoring metrics and greedy exposure rules. Keep source scores Float32, ranks Int16 and IDs Int32. Source files contain one row per unseen user–item pair, with nullable ranks for all four sources. Candidate files preserve active ranks, source count and separate fallback flags. Final sorting uses the unrounded fusion sum before writing Float32. The shared cached analytical scans and batch writes avoid a dense user-by-catalog matrix.

Run from the project root with the existing Bronze-derived temporal snapshots. Each command creates a distinct experiment directory.

```sh
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1
uv run hm-recsys run-hybrid-experiments --config configs/data_small_temporal.yaml
uv run hm-recsys run-hybrid-experiments --config configs/data_medium_temporal.yaml
uv run pytest -m "not integration" -v
uv run ruff check .
uv run mypy src
```

| Scale | Snapshot | Run directory |
| --- | --- | --- |
| small | small_temporal-8b63d485e89d3ab4 | artifacts/small_temporal/hybrid/e1078231d8fb45d2bd0c414f32c37e1c |
| medium | medium_temporal-56a3187b2c28b56e | artifacts/medium_temporal/hybrid/6e16972a5cd84411bcacf45051ca2749 |

The pre-change suite passed 26 tests. The final suite passed 31 with one integration test deselected. Ruff and strict mypy passed. The two pre-existing dependency deprecation warnings persisted.

## Recommended model configuration

Use **E with the seven extra retrieval features, compact LambdaRank and the existing exposure rules** as the Medium offline configuration for Stage 11. Its final NDCG improvement over re-ranked A was +0.001500 (+21.6%). Compared directly with raw refreshed ALS, final NDCG changed by +0.001725 (+25.7%). Small favored B with the original 13 features. Keep C as the lower-complexity retrieval comparator for the next independent time window.
