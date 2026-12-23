# Stage 10.1 — Temporal sampling and validation

## Problem statement

A shopper's later purchases could determine which of their earlier purchases reached a model. The same filter also removed later purchases that the system could not recommend. This experiment changes the sampling policy and repeats Stages 3–10 on the original seeded Small and Medium cohorts.

## Root cause of temporal data leakage

The original item selector grouped sampled transactions across all dates, sorted by purchase count, then by most recent purchase and article ID. Both the count and the recency tie-breaker included the label, validation and test periods. The row cap preferred the latest dates across the entire sample. When binding, that cap could displace training rows. The item cap bound on both scales. Neither transaction limit bound in these measured runs.

The customer sampler hashes unique customer-master IDs with seed 42. It does not consult purchase activity. Assigning integer IDs to retained entities was bookkeeping. Leakage arose when future purchases determined membership in the retained catalog and therefore the training interactions, features and candidate universe.

## Original sampling pipeline

Stage 2 produced typed Bronze Parquet. Stage 3 sampled customers, selected items and capped transactions, then indexed the surviving rows. Stage 4 counted backwards from their maximum date. Stages 6–9 fitted popularity, item neighbors, ALS and feature aggregates on train. Stage 10 refitted ALS and popularity on train plus the label window. Although model fits respected the date predicates, their inputs had already been filtered with future information.

## Corrected sampling pipeline

1. Reuse Bronze. Select customers with the original customer-master hash, seed and cohort limits.
2. Freeze the calendar before filtering. Both configurations pin the observation end to 2020-09-22. Train ends before August 12, ranker labels run from August 12 through August 25, validation from August 26 through September 8, and test starts September 9.
3. Rank items on pre-label purchase count, latest pre-label purchase and article ID. Apply the existing latest-first row cap to selected training rows only. Index the realized train catalog and train users with Int32.
4. Store every future transaction separately with raw customer and article IDs. A left join supplies optional model item indices. Cold recipients receive a separate evaluation identity. Split against the frozen dates in the snapshot manifest.
5. Generate up to 100 recommendations from historical data. Stage 9 serves train users. Stage 10 refreshes ALS factors and popularity on catalog interactions observed before validation. The train catalog stays fixed. User-history features and seen sets use all retained train rows and all ranker-label rows. Category metadata is available for training-catalog articles. Both periods use the same 13 feature definitions.

## Data leakage prevention strategy

The snapshot identity includes the frozen dates and SHA-256 digests of the sorted Silver outputs. Split creation verifies those files. ALS and item-neighbor artifacts are bound to their snapshot and train-file digest. Ranking checks raw/index consistency, date ranges and row counts. Candidate membership is fixed before target annotation. Validation truth originates from raw purchases and is checked against distinct raw user–article pairs. Test contributes only to partitioning, snapshot identity and integrity checks.

## Regression tests

A fixed-calendar Bronze fixture adds 100 purchases each of a new article and a previously unpopular article at the first label date with an active four-row training cap. The train rows, both mappings, popularity order and train feature tables stay identical. The snapshot identity changes. An unmapped validation article survives with its original ID. Separate checks cover repeat builds, adjacent cutoff dates, unseen-user popularity fallback, mismatched snapshots, different train bytes and damaged Silver files. The requested non-integration suite passed 26 tests with one deselected. The pre-change suite passed 24. Ruff and strict mypy passed before and after. Two existing dependency deprecation warnings remain.

Two independent builds on each scale produced identical snapshot IDs. A multiset comparison against Bronze verified every future transaction, including duplicate purchases, across ranker labels, validation and test. All 5,618 Small rows and all 23,090 Medium rows matched on customer, article, date, price and channel. Bronze row counts and file sizes matched the ingest manifest.

## Dataset statistics before and after

Arrows run from Stage 10 to Stage 10.1. Train counts describe actual model inputs. Validation and label rows include repeat purchases. Rankings and inclusion rates below use distinct user–article pairs.

| Scale | Train rows | Train users | Train items | Label rows | Validation rows | Validation users | Test rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 70130 → 71328 | 4439 → 4452 | 9743 → 10000 | 1241 → 1755 | 1335 → 2085 | 439 → 525 | 1074 → 1778 |
| medium | 396237 → 399976 | 18987 → 19012 | 29054 → 30000 | 6913 → 7550 | 7423 → 8404 | 2016 → 2119 | 6010 → 7136 |


| Scale | Ranking rows | Positive rows | Positive ratio | Effective groups | Validation candidate-hit users | Eligible label pair inclusion |
| --- | --- | --- | --- | --- | --- | --- |
| small | 443900 → 445200 | 36 → 31 | 0.0081% → 0.0070% | 33 → 31 | 45 → 39 | 4.592% → 5.158% |
| medium | 1898700 → 1901200 | 169 → 172 | 0.0089% → 0.0090% | 154 → 148 | 197 → 192 | 3.643% → 4.295% |


| Scale | Target | All pairs | Cold-user pairs | Cold-item pairs | Catalog exclusions | Seen pairs | Candidate misses | Eligible pairs | Hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small | stage9 | 1559 | 68 | 555 | 300 | 35 | 570 | 601 | 31 |
| small | validation | 1858 | — | 967 | 309 | 44 | 490 | 538 | 48 |
| medium | stage9 | 6762 | 425 | 1336 | 786 | 210 | 3833 | 4005 | 172 |
| medium | validation | 7577 | — | 3080 | 838 | 204 | 3225 | 3455 | 230 |


Cold items had no purchase before the training cutoff among sampled customers. Catalog exclusions had pre-cutoff purchases and fell outside the realized train catalog. Stage 9 attributes each miss once, checking train-user availability first. At validation, popularity fallback can serve cold users, so their eligible pairs remain in the denominator. Eligible pairs must have a catalog item the user has not previously purchased. Cold-user counts relative to the validation ALS history are small 46, medium 171.

## Model performance comparison

Primary scores average over every validation purchaser, using all of their actual purchases. Coverage divides distinct recommended articles by the catalog size at scoring. Diversity is the fraction of pairs with different categories. All Stage 10 methods share the same ALS top-100 candidates within a run.

| Scale | Stage 10 method | Recall@100 | Recall@10 | NDCG@10 | Hit@10 | Coverage@10 | Diversity@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | ALS | 0.043758 → 0.023339 | 0.012533 → 0.008037 | 0.009051 → 0.007247 | 0.029613 → 0.026667 | 0.111449 → 0.119900 | 0.860339 → 0.856889 |
| small | Default | 0.043758 → 0.023339 | 0.015502 → 0.005545 | 0.010054 → 0.004382 | 0.031891 → 0.020952 | 0.122097 → 0.121900 | 0.873197 → 0.896508 |
| small | Default + rules | 0.043758 → 0.023339 | 0.014262 → 0.004381 | 0.009345 → 0.003584 | 0.029613 → 0.017143 | 0.128283 → 0.126200 | 0.916376 → 0.917630 |
| small | Compact | 0.043758 → 0.023339 | 0.015290 → 0.008234 | 0.009377 → 0.005725 | 0.036446 → 0.026667 | 0.076057 → 0.065800 | 0.888838 → 0.902815 |
| small | Compact + rules | 0.043758 → 0.023339 | 0.013392 → 0.007615 | 0.008540 → 0.005381 | 0.031891 → 0.024762 | 0.077274 → 0.068500 | 0.919160 → 0.918857 |
| medium | ALS | 0.037241 → 0.029991 | 0.009383 → 0.007827 | 0.007292 → 0.006718 | 0.028770 → 0.024540 | 0.053146 → 0.054233 | 0.807826 → 0.800346 |
| medium | Default | 0.037241 → 0.029991 | 0.010355 → 0.006200 | 0.006523 → 0.005137 | 0.027282 → 0.023124 | 0.049345 → 0.038567 | 0.848942 → 0.853946 |
| medium | Default + rules | 0.037241 → 0.029991 | 0.008668 → 0.005625 | 0.006042 → 0.004747 | 0.026290 → 0.021708 | 0.049752 → 0.039233 | 0.896360 → 0.891686 |
| medium | Compact | 0.037241 → 0.029991 | 0.011452 → 0.009597 | 0.008498 → 0.007420 | 0.032738 → 0.031619 | 0.030442 → 0.034933 | 0.856184 → 0.834712 |
| medium | Compact + rules | 0.037241 → 0.029991 | 0.010292 → 0.008707 | 0.008149 → 0.006943 | 0.030754 → 0.029731 | 0.031155 → 0.036000 | 0.893659 → 0.886149 |


### Eligible-purchase validation

These secondary macro-averages include users with at least one eligible purchase. A correct fallback recommendation counts for cold users. Recall@100 scores the full candidate set.

| Scale | Method | Recall@100 | Recall@10 | NDCG@10 | Hit@10 |
| --- | --- | --- | --- | --- | --- |
| small | ALS | 0.088169 | 0.031963 | 0.021777 | 0.047945 |
| small | Default | 0.088169 | 0.018094 | 0.011834 | 0.037671 |
| small | Default + rules | 0.088169 | 0.013984 | 0.009669 | 0.030822 |
| small | Compact | 0.088169 | 0.027683 | 0.015435 | 0.047945 |
| small | Compact + rules | 0.088169 | 0.024258 | 0.014144 | 0.044521 |
| medium | ALS | 0.064385 | 0.019234 | 0.013654 | 0.034529 |
| medium | Default | 0.064385 | 0.012691 | 0.009115 | 0.032537 |
| medium | Default + rules | 0.064385 | 0.010954 | 0.008256 | 0.030544 |
| medium | Compact | 0.064385 | 0.020311 | 0.013583 | 0.044489 |
| medium | Compact + rules | 0.064385 | 0.018552 | 0.012781 | 0.041833 |


### Retrieval baselines at the train cutoff

Stages 6–8 fit on train and score validation. Stage 10 above also observes the intervening ranker-label window.

| Scale | Retrieval | Recall@100 | Recall@10 | NDCG@10 | Hit@10 | Coverage@10 |
| --- | --- | --- | --- | --- | --- | --- |
| small | als_filled | 0.042286 → 0.025154 | 0.011721 → 0.005894 | 0.007678 → 0.004264 | 0.029613 → 0.019048 | 0.114749 → 0.119900 |
| small | als_pure | 0.033361 → 0.019866 | 0.010203 → 0.005132 | 0.006469 → 0.003534 | 0.025057 → 0.015238 | 0.114749 → 0.119900 |
| small | global | 0.070819 → 0.044709 | 0.009466 → 0.004667 | 0.006807 → 0.003883 | 0.020501 → 0.017143 | 0.001642 → 0.001600 |
| small | item_filled | 0.023962 → 0.010512 | 0.002942 → 0.000762 | 0.002020 → 0.000731 | 0.011390 → 0.003810 | 0.171097 → 0.196500 |
| small | item_pure | 0.015037 → 0.005224 | 0.001424 → 0.000000 | 0.000811 → 0.000000 | 0.006834 → 0.000000 | 0.170173 → 0.195700 |
| small | recent | 0.039697 → 0.023442 | 0.007768 → 0.003429 | 0.005801 → 0.003325 | 0.015945 → 0.013333 | 0.002053 → 0.002000 |
| medium | als_filled | 0.034837 → 0.032721 | 0.008835 → 0.008726 | 0.007340 → 0.006773 | 0.025794 → 0.027843 | 0.053142 → 0.052033 |
| medium | als_pure | 0.029912 → 0.028183 | 0.008053 → 0.008006 | 0.006544 → 0.006026 | 0.022817 → 0.025012 | 0.053142 → 0.052033 |
| medium | global | 0.040640 → 0.036512 | 0.007153 → 0.005905 | 0.005003 → 0.004477 | 0.020833 → 0.019821 | 0.000551 → 0.000533 |
| medium | item_filled | 0.016736 → 0.010620 | 0.002801 → 0.002298 | 0.002015 → 0.001721 | 0.008929 → 0.006607 | 0.199869 → 0.212600 |
| medium | item_pure | 0.011191 → 0.005491 | 0.002020 → 0.001578 | 0.001219 → 0.000974 | 0.005952 → 0.003775 | 0.199697 → 0.212500 |
| medium | recent | 0.036666 → 0.032734 | 0.007817 → 0.006710 | 0.006454 → 0.005836 | 0.023810 → 0.022652 | 0.000654 → 0.000633 |


### Matched validation sensitivity analysis

For each scale, intersect both validation datasets on raw customer–article pairs. Keep each model’s original top ten and rescore both runs against the identical user-specific truth. The models and candidate catalogs still differ.

| Scale | Method | Shared users | Shared pairs | Recall@10 | NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| small | ALS | 439 | 1144 | 0.012533 → 0.013073 | 0.009051 → 0.010991 |
| small | Default | 439 | 1144 | 0.015502 → 0.008745 | 0.010054 → 0.006603 |
| small | Default + rules | 439 | 1144 | 0.014262 → 0.007201 | 0.009345 → 0.005592 |
| small | Compact | 439 | 1144 | 0.015290 → 0.013073 | 0.009377 → 0.008361 |
| small | Compact + rules | 439 | 1144 | 0.013392 → 0.012212 | 0.008540 → 0.007916 |
| medium | ALS | 2016 | 6640 | 0.009383 → 0.008783 | 0.007292 → 0.007311 |
| medium | Default | 2016 | 6640 | 0.010355 → 0.006935 | 0.006523 → 0.005659 |
| medium | Default + rules | 2016 | 6640 | 0.008668 → 0.006277 | 0.006042 → 0.005229 |
| medium | Compact | 2016 | 6640 | 0.011452 → 0.010908 | 0.008498 → 0.008038 |
| medium | Compact + rules | 2016 | 6640 | 0.010292 → 0.009821 | 0.008149 → 0.007505 |


On Medium, compact LightGBM had the highest full-truth NDCG@10 among the Stage 10 methods, at 0.007420. Its legacy score was 0.008498. On identical users and purchases its corrected score was 0.008038. Restoring purchases therefore explains part of the measured drop. On Small, refreshed ALS led the corrected runs at 0.007247. Re-ranking the Medium compact model raised diversity from 0.834712 to 0.886149 and reduced NDCG@10 to 0.006943.

## Resource usage

Each CLI operation ran in a fresh monitored process. Times cover the operation after CLI import. RSS is the process high-water mark in decimal MB. The ranker step includes validation ALS, both LightGBM fits, scoring, re-ranking and evaluation.

| Operation | Small seconds | Small RSS MB | Medium seconds | Medium RSS MB |
| --- | --- | --- | --- | --- |
| sample | 0.512 | 1354.0 | 1.216 | 1371.7 |
| split | 0.034 | 136.8 | 0.038 | 203.6 |
| evaluate | 0.143 | 135.5 | 1.069 | 167.5 |
| train-item-to-item | 0.330 | 138.4 | 1.826 | 222.2 |
| evaluate-item-to-item | 0.369 | 143.1 | 2.967 | 194.7 |
| train-als | 1.078 | 145.4 | 4.437 | 257.1 |
| evaluate-als | 0.610 | 155.1 | 5.066 | 216.3 |
| build-ranking-dataset | 1.253 | 323.5 | 9.274 | 646.3 |
| train-ranker | 3.933 | 339.6 | 13.681 | 525.4 |


Maximum observed system swap growth across the monitored operations was 0 bytes.

## Limitations

The full-truth comparison changes the number of users and the relevance denominator. It cannot identify the independent effects of catalog selection, training interactions and restored purchases. The matched comparison controls the scoring population only. The customer master lacks point-in-time registration dates. The cohort therefore measures recommendations to a fixed master-data sample. The experiment uses one validation window for early stopping and comparison. Test remains reserved.

## Engineering decisions

Both temporal YAML files inherit their scale-specific settings. Cohort sizes, seed, purchase tie-breakers, caps, ALS, item neighbors, candidate K, feature definitions, LambdaRank settings and re-ranking constraints carry over. Validation ALS can learn additional user interactions, but only with items in the train catalog. Evaluation-only indices cannot enlarge the trained item matrix. Users with no catalog interaction receive the popularity fallback.

Silver snapshots, Gold splits and rankings, and model artifacts use the separate names `small_temporal` and `medium_temporal`. Original Stage 10 results and the original report remain available. Reproduce legacy sampling with revision `697d8f5` and the original scale YAML. For corrected runs use `configs/data_small_temporal.yaml` or `configs/data_medium_temporal.yaml` with the existing CLI sequence shown in the resource table. Pass the newly trained model directories to the evaluation commands.

| Scale | Snapshot | Ranker run |
| --- | --- | --- |
| small | small_temporal-8b63d485e89d3ab4 | artifacts/small_temporal/ranker/522f1eeb9c54400eb6688f7918d52da7 |
| medium | medium_temporal-56a3187b2c28b56e | artifacts/medium_temporal/ranker/ff6c1302c9fb49a98b257aabc8bc9ff8 |


## Next steps

Stage 10.2 can use the corrected snapshots, frozen cutoffs and raw-ID evaluation protocol. Candidate misses and the low number of mixed-label training groups remain measurable constraints on ranking experiments.
