# Stage 11 — Portable recommendation bundles

## Objective

Reproduce the [Stage 10.2](stage10_2.md) validation recommender using only a versioned bundle and the installed Python runtime. A caller loads once and requests recommendations for successive customers. Both exported models reproduced every reference top ten and its order.

## Model selection

Medium E Extended is the default. Its retrievers are ALS, item neighbors, recent popularity and global popularity. Small serves B Extended, with ALS and item neighbors as active RRF sources. Small's 13-feature B variant had the higher offline NDCG in Stage 10.2. This export deliberately uses the requested 20-feature B variant. Each scale pins its reported hybrid run ID in its temporal YAML. An explicit run directory can select another compatible run.

| Scale | Snapshot | Source run | Exported history users | Catalog items |
| --- | --- | --- | --- | --- |
| small | small_temporal-8b63d485e89d3ab4 | e1078231d8fb45d2bd0c414f32c37e1c | 4479 | 10000 |
| medium | medium_temporal-56a3187b2c28b56e | 6e16972a5cd84411bcacf45051ca2749 | 19143 | 30000 |

## Bundle architecture

```mermaid
flowchart TD
    H[Train and ranker-label history] --> X[Build retrieval models and feature tables]
    L[Saved extended LightGBM] --> B[Temporary bundle]
    X --> B
    B --> V[Replay full validation audience]
    V --> P[Publish immutable version]
    P --> M[Load and verify once]
    M --> C[Pure sources and RRF top 100]
    C --> F[Feature lookup and pair features]
    F --> S[Score and apply exposure rules]
```

The build regenerates retrieval state because Stage 10.2 stored its candidate outputs. It verifies both historical Parquet hashes, split bounds, training catalog, selected sources, feature count, original model hash and snapshot identity. The native Extended LightGBM and its feature schema are copied. The historical recommendation instant and exclusive feature cutoff are both 2020-08-26. Validation references enter only the publication check. Test files are outside this workflow.

## Component inventory

One catalog stores the shared item mapping, product and category codes and item aggregates. One user table stores customer mapping, aggregates, preferred category and ALS membership. The exporter compares both fitted item mappings with the frozen catalog before persisting a single copy. The interaction CSR supplies each request's seen items. Both popularity files contain their complete ordered lists.

| Relative file | Small bytes | Medium bytes |
| --- | --- | --- |
| als/als.npz | 3830851 | 12802883 |
| als/interactions.npz | 138248 | 847444 |
| item_to_item/neighbors.npz | 1105735 | 4054099 |
| features/users.parquet | 201368 | 848385 |
| features/catalog.parquet | 135659 | 407074 |
| popularity/global.parquet | 38960 | 115988 |
| popularity/recent.parquet | 5017 | 18168 |
| ranker/model.txt | 4281 | 4536 |
| ranker/feature_schema.json | 823 | 823 |
| provenance.json | 1912 | 1965 |
| manifest.json | 4666 | 4724 |
| Total including manifest | 5467520 | 19106089 |

## Dependency isolation

The serving package imports the model runtime, shared feature expressions and integrity helpers. It has no dependency on a training pipeline, input Parquet directory or reference run. A separate build module handles fitting and offline comparisons. An integration test copied each bundle, started an isolated Python interpreter with a temporary working directory, disabled fitting and scanning, and confined Parquet reads to the copy. After loading it blocked additional model and Parquet loads. Known-customer and new-customer responses matched the original instance.

## Feature consistency

The loader checks all 20 feature names, order and dtypes in the manifest and feature schema, and checks the names in the native Booster. User features use all pre-cutoff history, including purchases outside the training catalog. ALS, item neighbors and popularity use catalog interactions. Known customers with only out-of-catalog purchases can therefore retain meaningful user features while lacking ALS evidence.

Serving shares candidate-row assembly, RRF, category match, price difference, typed matrix conversion, score ordering and greedy selection with offline code. An unknown customer receives zero purchase counts, null price and recency history, and the configured popularity policy. Missing ALS and neighbor evidence stays null. Active popularity sources contribute ranks normally. Global fill is separately flagged and receives zero RRF contribution. Product-code and category limits can yield fewer than ten results.

## Offline–serving parity

The comparison replayed each validation recipient through the loaded bundle. It checked pure ALS and neighbor items and ranks, hybrid candidate IDs, order, membership and fallback flags, typed features and nulls, ranking scores and order, final article IDs and list length. Integer fields and orders required exact equality. Source scores and Float32 features used absolute tolerance 0.000001. Ranking scores used absolute tolerance 0.000000001. Relative tolerance was zero. No score rounding was applied.

| Scale | Users | Top 100 exact | Final top ten exact | Max feature error | Max prediction error | Mismatched users |
| --- | --- | --- | --- | --- | --- | --- |
| small | 525 | 100.0% | 100.0% | 0.0 | 0.0 | 0 |
| medium | 2119 | 100.0% | 100.0% | 0.0 | 0.0 | 0 |

## Model versioning and integrity

Schema version 1 enumerates every component by relative path, byte size and SHA-256. The manifest records the dataset, source run, feature cutoff, model and history fingerprints, retrieval and ranking settings, versions and cardinalities. Checksummed provenance binds the native ranker and its experiment settings to the snapshot. The loader checks sparse matrix dimensions, populated user rows, item order, popularity coverage, schema and mapping uniqueness. It rejects extra files, missing files and symbolic links. Validation occurs in a sibling temporary directory before publication. Reusing an existing version raises an error.

## Memory usage

RSS values use decimal MB. Build peak covers retrieval export and full parity checking. Load peak is the fresh process high-water reading immediately after the loader returned. The post-load increment is relative to a process that already imported the installed runtime.

| Metric | Small | Medium |
| --- | --- | --- |
| RSS before load (MB) | 160.8 | 160.8 |
| RSS after load (MB) | 209.1 | 247.2 |
| Increment (MB) | 48.3 | 86.3 |
| Peak through load (MB) | 209.1 | 247.2 |

| Scale | Build and parity s | Peak build RSS MB | Observed swap growth bytes |
| --- | --- | --- | --- |
| small | 3.395 | 275.1 | 0 |
| medium | 15.516 | 399.1 | 0 |

## Loading performance

Each measurement loaded a copy from a temporary directory in a new Python process. Load timing includes checksums, deserialization, mapping checks and runtime lookup construction. Process startup and copying are outside the timed section. The first request was timed separately. Filesystem cache state was uncontrolled.

| Metric | Small | Medium |
| --- | --- | --- |
| Load (ms) | 25.87 | 49.12 |
| First request (ms) | 3.015 | 3.094 |

## Inference latency

After 20 warm-up requests each benchmark issued 1,000 sequential, single-customer requests with seed 42. Every tenth request used an unknown customer. The other requests sampled pre-cutoff users. Each timed call generated candidates, looked up features, predicted scores and re-ranked. Sequential throughput uses elapsed time across the complete warm loop. Prediction used one LightGBM thread. These are in-process measurements.

| Metric | Small | Medium |
| --- | --- | --- |
| Mean (ms) | 1.702 | 2.079 |
| P50 (ms) | 1.666 | 2.036 |
| P95 (ms) | 2.148 | 2.770 |
| P99 (ms) | 2.385 | 3.343 |
| Sequential requests/s | 586.902 | 480.725 |

## Validation results

The pre-change suite had 31 passing non-integration tests. The final suite passed 40, with three integration cases deselected. Both Stage 11 integration cases passed separately. Ruff and strict mypy passed. The existing Starlette and LightGBM deprecation warnings remain. Synthetic cases covered relocation, new customers, short lists, repeated requests, corrupt components, feature order, unsupported versions, snapshot mismatches, CSR dimensions, invalid mappings and symlinks.

```sh
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
uv run hm-recsys build-model-bundle --config configs/data_small_temporal.yaml
uv run hm-recsys build-model-bundle --config configs/data_medium_temporal.yaml
SMALL=artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c
MEDIUM=artifacts/model_bundle/medium_temporal/v1-6e16972a5cd84411bcacf45051ca2749
uv run hm-recsys validate-model-bundle --bundle-dir "$MEDIUM"
uv run hm-recsys benchmark-model-bundle --bundle-dir "$SMALL"
uv run hm-recsys benchmark-model-bundle --bundle-dir "$MEDIUM"
uv run hm-recsys recommend --bundle-dir "$MEDIUM" --customer-id stage11-example --k 10
uv run pytest -m "not integration" -v
uv run pytest -m integration tests/integration/test_model_bundle.py -v
uv run ruff check .
uv run mypy src
```

The resource JSON files under `reports/resource_usage/` contain build and benchmark measurements. Large bundles and local customer mappings are Git-ignored.

## Limitations

The bundles serve the frozen validation cutoff. They do not incorporate purchases arriving after that instant. Exact parity establishes faithful replay of the chosen model on this dataset. It does not establish performance on another time window. Latency measures a single in-process caller. HTTP overhead, concurrent load and production tail behavior remain unmeasured.

## Next steps

A future API can instantiate one `Recommender(ModelBundle.load(path))` per worker at startup and call `recommend(customer_id, k)` per request. The next serving-stage checks are concurrent throughput, per-worker memory and version rollout.
