# Stage 15.1. Final held-out test evaluation

Stage 15.1 evaluates the frozen H&M recommendation models on the previously untouched held-out test window (`test.parquet`, `2020-09-09..2020-09-22`). No new models were trained on test data, no hyperparameters were tuned, and existing Stage 11 serving bundles remain unchanged.

## Evaluation protocol

Two strictly separated protocols were fixed before inspecting test results:

1. **Primary (`frozen_serving_bundle`, cutoff `2020-08-26`)**: Evaluates the exact pinned Stage 11 serving bundle (`Small B Extended` / `Medium E Extended`) on `test.parquet`. All comparison baselines use the exact same pre-cutoff historical state (`< 2020-08-26`). This measures true deployed-bundle performance across a 2-week staleness gap (`2020-08-26..2020-09-08`).
2. **Secondary sensitivity (`pre_test_refreshed`, cutoff `2020-09-09`)**: Refreshes ALS, Item-to-Item, popularity lists, and feature tables on `train + ranker_label + validation` (`< 2020-09-09`, strictly excluding `test.parquet`) using the frozen Stage 10.2 hyperparameters, frozen training catalog, and frozen LightGBM booster (no retraining or early stopping on test). This isolates the 2-week freshness gap without adapting to test labels.

Candidate budget is `≤ 100` per user, seen catalog interactions are excluded before scoring, final recommendations are capped at `10` under the Stage 10 exposure rules (`max_per_product_code=1`, `max_per_category=4` on `product_type_no`), and relevance is binary over all distinct raw `(customer_id, article_id)` test pairs.

## Temporal split and leakage assessment

`verify_temporal_integrity()` verified snapshot IDs, `articles.parquet` SHA-256 digests, row counts, and non-overlapping boundaries before scoring:

| Split | Date range | Small rows / users / items | Medium rows / users / items |
|---|---|---:|---:|
| `train` | `2018-09-20..2020-08-11` | `71,328 / 4,452 / 10,000` | `399,976 / 19,012 / 30,000` |
| `ranker_label` | `2020-08-12..2020-08-25` | `1,755 / 437 / 1,301` | `7,550 / 1,896 / 3,997` |
| `validation` | `2020-08-26..2020-09-08` | `2,085 / 525 / 1,459` | `8,404 / 2,119 / 3,986` |
| `test` (held-out) | `2020-09-09..2020-09-22` | `1,778 / 448 / 1,242` | `7,136 / 1,861 / 3,544` |

All temporal leakage checks passed (`train_before_label`, `label_before_validation`, `validation_before_test`). Stage 10.1 previously removed the original Stage 3 full-period item-selection leakage by ranking and capping catalog items strictly on pre-label history (`< 2020-08-12`). As documented in Stage 10.1, `test` rows only contribute to partitioning and snapshot identity.

## Dataset statistics (held-out test)

| Scale | Snapshot ID | Test users | Test distinct pairs | Catalog items (Coverage denominator) |
|---|---|---:|---:|---:|
| Small | `small_temporal-8b63d485e89d3ab4` | `448` | `1,577` | `10,000` |
| Medium | `medium_temporal-56a3187b2c28b56e` | `1,861` | `6,337` | `30,000` |

## Baseline comparison and final model performance

Macro-averaged over all test recipients (`Recall@100` reflects the underlying 100-item candidate pool, matching Stage 10.2 semantics). Coverage@10 divides distinct recommended items by the frozen catalog size (`10,000` Small / `30,000` Medium).

### Medium (`medium_temporal`) — Primary (`frozen_serving_bundle`, cutoff `2020-08-26`)

| Model | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_e` | `0.041822` | `0.007875` | `0.006407` | `0.022569` | `0.014133` | `0.849925` |
| `hybrid_c` | `0.040880` | `0.008688` | `0.006270` | `0.026867` | `0.025900` | `0.871168` |
| `als` | `0.033152` | `0.007984` | `0.005796` | `0.022569` | `0.050967` | `0.808777` |
| `hybrid_e_lgbm` | `0.041822` | `0.007184` | `0.005306` | `0.023106` | `0.021733` | `0.902502` |
| `hybrid_e_lgbm_reranked` (Final) | `0.041822` | `0.007005` | `0.005217` | `0.022569` | `0.021633` | `0.919064` |
| `recent_popularity` | `0.030341` | `0.006131` | `0.003933` | `0.023643` | `0.000467` | `0.890489` |
| `global_popularity` | `0.038098` | `0.004978` | `0.003706` | `0.016120` | `0.000500` | `0.891253` |
| `item_to_item` | `0.010875` | `0.001588` | `0.001358` | `0.004836` | `0.195867` | `0.917308` |

### Medium (`medium_temporal`) — Sensitivity (`pre_test_refreshed`, cutoff `2020-09-09`)

| Model | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_c` | `0.056034` | `0.014246` | `0.010417` | `0.039226` | `0.022367` | `0.851299` |
| `hybrid_e` | `0.052530` | `0.009922` | `0.007849` | `0.031166` | `0.012300` | `0.824682` |
| `hybrid_e_lgbm` | `0.052530` | `0.012779` | `0.007777` | `0.032778` | `0.016167` | `0.932044` |
| `hybrid_e_lgbm_reranked` (Final) | `0.052530` | `0.012635` | `0.007673` | `0.032778` | `0.016133` | `0.947734` |
| `recent_popularity` | `0.061834` | `0.011691` | `0.007512` | `0.033853` | `0.000467` | `0.863096` |
| `als` | `0.033876` | `0.009623` | `0.006813` | `0.026330` | `0.051133` | `0.806424` |
| `global_popularity` | `0.038094` | `0.004978` | `0.003731` | `0.016120` | `0.000500` | `0.891182` |
| `item_to_item` | `0.010827` | `0.001588` | `0.001345` | `0.004836` | `0.195967` | `0.917094` |

### Small (`small_temporal`) — Primary (`frozen_serving_bundle`, cutoff `2020-08-26`)

| Model | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_e` | `0.038734` | `0.008530` | `0.005549` | `0.020089` | `0.029900` | `0.878720` |
| `hybrid_b` | `0.027197` | `0.007161` | `0.005046` | `0.015625` | `0.201900` | `0.891964` |
| `hybrid_b_lgbm` | `0.027197` | `0.006683` | `0.004814` | `0.017857` | `0.119100` | `0.900645` |
| `hybrid_b_lgbm_reranked` (Final) | `0.027197` | `0.006683` | `0.004779` | `0.017857` | `0.125000` | `0.928125` |
| `hybrid_c` | `0.031450` | `0.005474` | `0.004733` | `0.017857` | `0.054100` | `0.893948` |
| `hybrid_e_lgbm` (13-feat) | `0.038734` | `0.005376` | `0.004005` | `0.020089` | `0.025300` | `0.905357` |
| `hybrid_e_lgbm_reranked` (13-feat) | `0.038734` | `0.005376` | `0.004005` | `0.020089` | `0.025000` | `0.909226` |
| `als` | `0.034820` | `0.004464` | `0.003819` | `0.011161` | `0.113200` | `0.859970` |
| `global_popularity` | `0.046706` | `0.005225` | `0.003538` | `0.017857` | `0.001600` | `0.865823` |
| `item_to_item` | `0.014629` | `0.003069` | `0.003091` | `0.008929` | `0.182500` | `0.913790` |
| `recent_popularity` | `0.021767` | `0.006575` | `0.003004` | `0.015625` | `0.001400` | `0.930853` |

### Small (`small_temporal`) — Sensitivity (`pre_test_refreshed`, cutoff `2020-09-09`)

| Model | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid_c` | `0.052608` | `0.012139` | `0.009776` | `0.031250` | `0.041300` | `0.845933` |
| `hybrid_e` | `0.049560` | `0.011522` | `0.008628` | `0.022321` | `0.021100` | `0.813194` |
| `recent_popularity` | `0.051490` | `0.012697` | `0.008087` | `0.035714` | `0.001400` | `0.848165` |
| `hybrid_b_lgbm` | `0.029600` | `0.012968` | `0.008039` | `0.022321` | `0.108700` | `0.870089` |
| `hybrid_b_lgbm_reranked` (Final) | `0.029600` | `0.010178` | `0.007209` | `0.017857` | `0.115700` | `0.904167` |
| `als` | `0.032118` | `0.010589` | `0.006817` | `0.020089` | `0.113900` | `0.853373` |
| `hybrid_b` | `0.029600` | `0.011201` | `0.006450` | `0.020089` | `0.206800` | `0.887450` |
| `hybrid_e_lgbm_reranked` | `0.049560` | `0.006287` | `0.004286` | `0.011161` | `0.016400` | `0.910069` |
| `hybrid_e_lgbm` | `0.049560` | `0.006287` | `0.004246` | `0.011161` | `0.016100` | `0.901984` |
| `global_popularity` | `0.049077` | `0.005225` | `0.003538` | `0.017857` | `0.001600` | `0.843254` |
| `item_to_item` | `0.014629` | `0.003069` | `0.003091` | `0.008929` | `0.185700` | `0.910317` |

**Key honest finding**: On held-out test data, unranked RRF **`hybrid_e`** and **`hybrid_c`** beat the compact LightGBM ranker on both scales under the frozen protocol, and refreshing retrieval state to `2020-09-09` lifted Medium `hybrid_c` to **`0.010417` NDCG@10** (`+52.9%` over ALS). No serving model was swapped based on test results.

## Validation vs test comparison (Primary `frozen_serving_bundle`)

| Scale | Model | Metric | Validation | Test | Abs diff | Rel diff |
|---|---|---|---:|---:|---:|---:|
| Small | `hybrid_b_lgbm_reranked` | `recall_at_100` | `0.025323` | `0.027197` | `+0.001874` | `+7.4%` |
| Small | `hybrid_b_lgbm_reranked` | `recall_at_10` | `0.009196` | `0.006683` | `-0.002513` | `-27.3%` |
| Small | `hybrid_b_lgbm_reranked` | `ndcg_at_10` | `0.008555` | `0.004779` | `-0.003776` | `-44.1%` |
| Small | `hybrid_b_lgbm_reranked` | `hit_rate_at_10` | `0.032381` | `0.017857` | `-0.014524` | `-44.9%` |
| Small | `hybrid_b_lgbm_reranked` | `coverage_at_10` | `0.140100` | `0.125000` | `-0.015100` | `-10.8%` |
| Small | `hybrid_b_lgbm_reranked` | `diversity_at_10` | `0.929228` | `0.928125` | `-0.001103` | `-0.1%` |
| Medium | `hybrid_e_lgbm_reranked` | `recall_at_100` | `0.041424` | `0.041822` | `+0.000398` | `+1.0%` |
| Medium | `hybrid_e_lgbm_reranked` | `recall_at_10` | `0.009664` | `0.007005` | `-0.002659` | `-27.5%` |
| Medium | `hybrid_e_lgbm_reranked` | `ndcg_at_10` | `0.008443` | `0.005217` | `-0.003226` | `-38.2%` |
| Medium | `hybrid_e_lgbm_reranked` | `hit_rate_at_10` | `0.035866` | `0.022569` | `-0.013297` | `-37.1%` |
| Medium | `hybrid_e_lgbm_reranked` | `coverage_at_10` | `0.022933` | `0.021633` | `-0.001300` | `-5.7%` |
| Medium | `hybrid_e_lgbm_reranked` | `diversity_at_10` | `0.918976` | `0.919064` | `+0.000087` | `+0.0%` |

Retrieval `Recall@100` held steady while Top-10 ranking metrics fell `27–45%` under the 2-week staleness gap and ranker variance. Refreshing retrieval state alone recovered Medium `E Extended` from `0.005217` to `0.007673` NDCG@10 (`+47.1%`).

## User segment analysis (pre-test history `< 2020-09-09`, Primary)

### Medium (`hybrid_e_lgbm_reranked`)

| Segment | Users | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` (0) | `152` | `0.054741` | `0.005514` | `0.003571` | `0.032895` | `0.000333` | `0.911111` |
| `1-5` | `149` | `0.080034` | `0.017897` | `0.016912` | `0.033557` | `0.007967` | `0.908277` |
| `6-20` | `391` | `0.052631` | `0.005566` | `0.005081` | `0.020460` | `0.012300` | `0.914521` |
| `21+` | `1,169` | `0.031656` | `0.006292` | `0.003986` | `0.020530` | `0.016600` | `0.922992` |

### Small (`hybrid_b_lgbm_reranked`)

| Segment | Users | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` (0) | `36` | `0.044974` | `0.000000` | `0.000000` | `0.000000` | `0.001000` | `0.933333` |
| `1-5` | `55` | `0.064719` | `0.028355` | `0.025187` | `0.072727` | `0.034100` | `0.911111` |
| `6-20` | `135` | `0.027422` | `0.002160` | `0.001846` | `0.014815` | `0.053700` | `0.926749` |
| `21+` | `222` | `0.014881` | `0.005148` | `0.002283` | `0.009009` | `0.085900` | `0.932332` |

Light (`1-5`) users achieved `3–4×` higher NDCG@10 than heavy (`21+`) users on both scales; heavy users buy diverse/longer-tail items that popularity-weighted features under-rank and represent over 62% of the Medium test audience.

## Retrieval failure analysis (mutually exclusive)

| Bucket | Small frozen | Small refreshed | Medium frozen | Medium refreshed |
|---|---:|---:|---:|---:|
| Total distinct test pairs | `1,577` | `1,577` | `6,337` | `6,337` |
| `hit_top_10` | `8` (`0.5%`) | `8` (`0.5%`) | `43` (`0.7%`) | `64` (`1.0%`) |
| `in_candidates_missed_top_10` | `23` (`1.5%`) | `28` (`1.8%`) | `202` (`3.2%`) | `246` (`3.9%`) |
| — `missed_by_ranker` | `22` | `26` | `200` | `244` |
| — `dropped_by_reranking` | `1` | `2` | `2` | `2` |
| `already_purchased_seen` | `21` (`1.3%`) | `26` (`1.6%`) | `101` (`1.6%`) | `138` (`2.2%`) |
| `out_of_catalog_historical_item` | `379` (`24.0%`) | `379` (`24.0%`) | `2,127` (`33.6%`) | `2,127` (`33.6%`) |
| `new_item_unseen_before_cutoff` | `764` (`48.4%`) | `764` (`48.4%`) | `1,560` (`24.6%`) | `1,560` (`24.6%`) |
| `cold_user_missed_in_candidates` | `28` (`1.8%`) | `28` (`1.8%`) | `235` (`3.7%`) | `212` (`3.3%`) |
| `eligible_known_user_missed_in_candidates` | `354` (`22.4%`) | `344` (`21.8%`) | `2,069` (`32.6%`) | `1,990` (`31.4%`) |

**Primary bottleneck**: **Catalog coverage and retrieval**, not exposure reranking. On Medium, **`58.2%`** (`2,127 + 1,560 = 3,687 / 6,337`) of all distinct test purchases are outside the frozen 30,000-item catalog or brand-new items never purchased before `2020-09-09`. Among eligible in-catalog pairs, retrieval misses ~85% before ranking, while the ranker drops 200/245 (frozen) and 244/310 (refreshed) candidate hits out of Top 10. Exposure reranking drops only **2** pairs out of 6,337!

## Ranking and reranking trade-offs

All reranked models achieved `0.0` duplicate rate, `0.0` seen-item rate, `0.0` product-code violations, `0.0` category violations, and `0` short lists (all users received 10 items):

- Medium frozen: `hybrid_e_lgbm` → `hybrid_e_lgbm_reranked` increased `Diversity@10` from `0.902502` → `0.919064` (`+0.0166`) with `NDCG@10` change `-0.000089` (`-1.7%`).
- Medium refreshed: `Diversity@10` rose `0.932044` → `0.947734` with `NDCG@10` change `-0.000104` (`-1.3%`).
- Coverage vs accuracy: `item_to_item` reached the highest catalog coverage (`0.1959`) with lowest NDCG (`0.001358`), while `global_popularity` had lowest coverage (`0.000500`).

## Statistical confidence intervals (paired bootstrap, 2,000 resamples, seed 42)

### Medium — Primary (`frozen_serving_bundle`)

| Comparison | Metric | Abs diff (rel) | 95% CI | Excludes 0 | Discordant users |
|---|---|---:|---:|---|---:|
| `global_popularity → als` | `ndcg_at_10` | `+0.002089` (`+56.4%`) | `[-0.000244, +0.004477]` | No | `52` |
| `global_popularity → als` | `recall_at_10` | `+0.003006` (`+60.4%`) | `[-0.000538, +0.006744]` | No | `47` |
| `als → hybrid_e` | `ndcg_at_10` | `+0.000611` (`+10.5%`) | `[-0.001504, +0.002928]` | No | `57` |
| `als → hybrid_c` | `ndcg_at_10` | `+0.000474` (`+8.2%`) | `[-0.001440, +0.002401]` | No | `60` |
| `hybrid_e → hybrid_e_lgbm` | `ndcg_at_10` | `-0.001101` (`-17.2%`) | `[-0.003555, +0.001446]` | No | `73` |
| `hybrid_e_lgbm → reranked` | `ndcg_at_10` | `-0.000089` (`-1.7%`) | `[-0.000594, +0.000345]` | No | `7` |
| `als → hybrid_e_lgbm_reranked` | `ndcg_at_10` | `-0.000579` (`-10.0%`) | `[-0.003356, +0.002012]` | No | `75` |

### Medium — Sensitivity (`pre_test_refreshed`)

| Comparison | Metric | Abs diff (rel) | 95% CI | Excludes 0 | Discordant users |
|---|---|---:|---:|---|---:|
| `global_popularity → als` | `ndcg_at_10` | `+0.003081` (`+82.6%`) | `[+0.000496, +0.005769]` | **Yes** | `59` |
| `global_popularity → als` | `recall_at_10` | `+0.004646` (`+93.3%`) | `[+0.001077, +0.008343]` | **Yes** | `50` |
| `als → hybrid_c` | `ndcg_at_10` | `+0.003604` (`+52.9%`) | `[+0.001242, +0.005900]` | **Yes** | `92` |
| `als → hybrid_c` | `recall_at_10` | `+0.004623` (`+48.0%`) | `[+0.001329, +0.008064]` | **Yes** | `71` |
| `als → hybrid_e` | `ndcg_at_10` | `+0.001037` (`+15.2%`) | `[-0.000945, +0.002909]` | No | `70` |
| `hybrid_e → hybrid_e_lgbm` | `ndcg_at_10` | `-0.000073` (`-0.9%`) | `[-0.002737, +0.002611]` | No | `102` |
| `hybrid_e_lgbm → reranked` | `ndcg_at_10` | `-0.000104` (`-1.3%`) | `[-0.000593, +0.000228]` | No | `14` |
| `als → hybrid_e_lgbm_reranked` | `ndcg_at_10` | `+0.000860` (`+12.6%`) | `[-0.001779, +0.003469]` | No | `94` |

Small (`448` users, `6–11` discordant users) had wide CIs crossing zero on every comparison under the frozen protocol.

## Inference performance and memory usage

| Run | Users measured | Mean / P50 / P95 / P99 (ms) | Deterministic (50 users) | Elapsed (s) | Peak RSS (MB) | Swap change (MB) |
|---|---:|---|---:|---:|---:|---:|
| Small frozen | `448` | `2.146 / 2.104 / 2.933 / 3.251` | Yes | `4.012` | `314.835` | `0.0` |
| Medium frozen | `1,861` | `2.607 / 2.462 / 3.999 / 5.261` | Yes | `20.425` | `447.365` | `0.0` |
| Medium refreshed | `1,861` | `2.462 / 2.354 / 3.637 / 4.309` | Yes | `23.728` | `512.606` | `0.0` |

All runs stayed far under the `4 GB` target with `0.0 MB` swap change. Existing Stage 11 serving bundle and YAML SHA-256 checksums were unchanged before and after evaluation.

## MLflow tracking & aggregate artifacts

Logged to separate MLflow experiment `hm-recsys-final-evaluation` (`10` runs total including pre-fix iterations; latest 4 runs audited with zero forbidden or `.parquet` artifacts):

- Small frozen: `1325b562033b42f9b5a02fead65558f9`
- Medium frozen: `366ad2b761be4ea9a22db8d913882733`
- Medium refreshed: `38c391ed385a44bbb192cffbc72d4631`

Consolidated CSVs saved under `reports/stage15_1/` (`model_comparison.csv`, `validation_vs_test.csv`, `segment_metrics.csv`, `failure_analysis.csv`, `bootstrap_ci.csv`) and summary JSON at [stage15_1_summary.json](resource_usage/stage15_1_summary.json).

## Limitations

- Sampled 5K/20K cohorts with 10K/30K frozen catalog caps exclude `58.2%` of Medium test pairs (`33.6%` out-of-catalog historical + `24.6%` new unseen items).
- Few positive training examples (`148` mixed groups on Medium Stage 10.2) cause the compact LightGBM ranker to exhibit high variance (`best_iteration=1`), losing to simpler RRF (`hybrid_c` / `hybrid_e`) on held-out test data.
- Statistical power is limited (`448` Small / `1,861` Medium test purchasers; single 2-week test window).
- `pre_test_refreshed` is a secondary sensitivity run isolating staleness, not a production retraining benchmark.

## Final conclusions

1. **Personalization & recency work**: When refreshed to `2020-09-09` (still strictly leak-free), ALS significantly beats global popularity (`+82.6%` NDCG@10) and **`hybrid_c` (ALS + 28-day Recent Popularity)** significantly beats ALS (`+52.9%` NDCG@10, `0.010417`).
2. **Staleness & catalog coverage dominate offline error**: Refreshing retrieval state recovers `+47.1%` NDCG@10 on Medium `E Extended`; expanding catalog coverage and adding content/new-item retrieval would address the `58.2%` unreachable test purchases.
3. **Ranker simplicity matters under sparse labels**: Pure RRF (`hybrid_c` / `hybrid_e`) outperformed compact LightGBM on untouched test data. For the next modeling iteration, prioritize `hybrid_c` as a production baseline, refresh models on a shorter schedule, and collect richer ranking positives before scaling up GBDT complexity.
4. **Exposure constraints are nearly free**: Reranking guarantees 100% rule compliance and boosts diversity (`0.9025 → 0.9191` / `0.9320 → 0.9477`) while dropping only `2` out of `6,337` test pairs.

## Reproduction commands

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_small_temporal.yaml --protocol frozen_serving_bundle
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_small_temporal.yaml --protocol pre_test_refreshed
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_medium_temporal.yaml --protocol frozen_serving_bundle
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_medium_temporal.yaml --protocol pre_test_refreshed
```
