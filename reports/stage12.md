# Stage 12. FastAPI recommendation serving

One Uvicorn worker serves the verified Stage 11 Medium E Extended bundle by default. The same application serves Small B Extended with `MODEL_BUNDLE_DIR`. The API uses the bundle's snapshot, cutoff, retrieval sources, LightGBM model and reranking settings. All requests use live inference or stored item neighbors. The experiments use the validation audience and existing model artifacts.

## Architecture and lifecycle

FastAPI lifespan resolves the configured path, calls `ModelBundle.load` once per worker, and publishes one `Recommender` on application state. Stage 11 checksums, schema and mapping checks run before readiness. Invalid bundles raise during startup and Uvicorn exits. Shutdown clears the service reference. Synchronous inference handlers run in FastAPI's thread pool. A per-worker lock serializes calls to the shared native predictor. The similar-item handler reads a single sparse neighbor row in stored order and excludes the input article and duplicates.

| GET endpoint | Input | Successful response |
|---|---|---|
| `/health` | None | Process status and application version |
| `/ready` | None | Loaded flag and model version |
| `/model-info` | None | Version, snapshot, cutoff, model family, retrieval sources, ranker, feature count, candidate limit, bundle schema and load timestamp |
| `/recommendations/{user_id}` | 1–128 ASCII letters, digits, underscores or hyphens. Default k=10, range 1–10 | Ordered ten-digit article IDs, ranks, native ranking scores, source evidence and fallback flags. Diversity constraints can produce a shorter list. |
| `/similar-items/{item_id}` | 1–10 decimal digits. Default k=10, range 1–50 | Ranked neighbors with stored similarity scores. A catalog item with no neighbors returns an empty list. |

Cold users receive the bundle's popularity-based candidates and go through the existing ranking rules. Response-level `fallback_used` covers cold users and results containing fallback candidates. Per-item `is_fallback` describes the bundle's candidate evidence. A ranking score is a LightGBM output on the model's native scale.

Invalid parameters return 422, unknown articles return 404, and requests reaching a model-dependent handler without initialized state receive 503. Unexpected handler failures return a generic 500. The normal startup sequence only accepts traffic after initialization. The middleware records route templates, method, status, duration, model version, fallback when available, and the generated `X-Request-ID`. It disables Uvicorn's raw-path access records. The benchmark checks the captured server log for customer IDs.

## Request examples

Commands target the README's default Medium server. The health response retains the original application version field.

```sh
curl -sS http://127.0.0.1:8000/health
# {"status":"ok","version":"0.1.0"}
curl -sS 'http://127.0.0.1:8000/recommendations/stage12-example?k=1'
curl -sS 'http://127.0.0.1:8000/similar-items/0108775015?k=1'
```

For the synthetic new user, the live server returned `strategy="popularity"`, `fallback_used=true`, and one result with article ID `0751471001`. For item `0108775015`, it returned neighbor `0108775044` at rank 1 with similarity 0.36159130930900574.

## Offline, serving and API parity

The existing Stage 11 integration tests verify offline-to-Python parity. Stage 12 reads the pinned extended validation run's user indices and joins them to the evaluation-user mapping. For every user it compares the HTTP response with an independently loaded Python engine, including article IDs, order, ranks, scores, sources, flags, count and version. Each scale also exercises a synthetic new user, repeated requests, concurrent requests for different users and the stored neighbor lookup.

| Validation audience | Matched / evaluated | Agreement |
|---|---:|---:|
| Small | 525 / 525 | 100% |
| Medium | 2,119 / 2,119 | 100% |

A separate live socket check compares 20 concurrent responses per scale with the sequential response for the same user. It compares the full JSON body except elapsed time. No user-level output is retained in the benchmark files.

## HTTP benchmark

Python 3.11 on the local Mac, one fresh Uvicorn worker per bundle, no reload, seed 42. Startup spans process creation through the first successful readiness poll. Load time spans bundle validation and engine initialization. The first recommendation precedes 20 warmups. Each timed batch uses 90% distinct ALS users sampled without replacement within the batch and 10% new synthetic IDs. A separate HTTPX client process reuses connections (up to 20) and applies a 10-second timeout. Concurrency is the limit on simultaneous requests. Each concurrent batch has 200 requests. The last batch repeats concurrency 20.

Response `latency_ms` covers handler entry through inference or neighbor lookup and item conversion, including waiting for the prediction lock. Middleware duration also includes validation, dispatch and response preparation. The latency percentiles below measure successful client-observed HTTP round trips. Throughput uses successful requests divided by batch wall time. RSS is sampled in the worker process every 25 ms and at checkpoints. Swap is system-wide. All memory values use decimal MB.

```sh
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for scale in small medium; do
  case "$scale" in
    small) version=v1-e1078231d8fb45d2bd0c414f32c37e1c ;;
    medium) version=v1-6e16972a5cd84411bcacf45051ca2749 ;;
  esac
  uv run --group api python scripts/benchmark_api.py \
    --bundle-dir "artifacts/model_bundle/${scale}_temporal/$version" \
    --output "reports/resource_usage/stage12_${scale}.json"
done
```

### Startup and first recommendation

| Bundle | Startup (s) | Load (ms) | First RTT (ms) |
|---|---|---|---|
| small | 0.598 | 24.568 | 5.948 |
| medium | 0.655 | 51.243 | 9.452 |

### Sequential and concurrent requests

| Bundle | Concurrency | Success / attempts | Mean ms | P50 ms | P95 ms | P99 ms | Req/s | Known mean ms | New mean ms |
|---|---|---|---|---|---|---|---|---|---|
| small | 1 | 100 / 100 | 2.372 | 2.336 | 2.855 | 2.992 | 420.566 | 2.402 | 2.097 |
| small | 1 | 1000 / 1000 | 2.406 | 2.349 | 2.847 | 3.126 | 414.744 | 2.445 | 2.061 |
| small | 5 | 200 / 200 | 9.863 | 9.809 | 11.213 | 12.708 | 500.921 | 9.929 | 9.267 |
| small | 10 | 200 / 200 | 19.390 | 19.611 | 22.236 | 26.791 | 503.527 | 19.442 | 18.929 |
| small | 20 | 200 / 200 | 40.227 | 39.740 | 57.700 | 59.134 | 474.025 | 40.345 | 39.165 |
| small | 20 | 200 / 200 | 40.309 | 41.445 | 50.370 | 52.003 | 471.172 | 40.398 | 39.504 |
| medium | 1 | 100 / 100 | 2.888 | 2.853 | 3.584 | 4.140 | 345.422 | 2.965 | 2.200 |
| medium | 1 | 1000 / 1000 | 2.787 | 2.725 | 3.501 | 4.352 | 358.090 | 2.861 | 2.129 |
| medium | 5 | 200 / 200 | 12.170 | 12.080 | 14.085 | 15.205 | 406.605 | 12.257 | 11.383 |
| medium | 10 | 200 / 200 | 23.669 | 23.974 | 25.658 | 26.442 | 412.936 | 23.727 | 23.147 |
| medium | 20 | 200 / 200 | 46.185 | 47.957 | 50.278 | 50.671 | 411.455 | 46.248 | 45.610 |
| medium | 20 | 200 / 200 | 46.538 | 48.137 | 51.257 | 52.340 | 409.670 | 46.592 | 46.052 |

Both bundles completed all 1,900 timed requests with zero errors and zero timeouts. The JSON files include per-group percentiles. At higher concurrency callers queue behind the shared predictor. Throughput changes much less than tail latency.

### Stage 11 Python and Stage 12 HTTP

Medium E Extended, 1,000 sequential warm requests. Stage 11 used a separately sampled workload and measured the Python call. These runs cannot isolate transport cost.

| Metric | Stage 11 Python | Stage 12 HTTP |
|---|---|---|
| Average latency (ms) | 2.079 | 2.787 |
| P50 (ms) | 2.036 | 2.725 |
| P95 (ms) | 2.77 | 3.501 |
| P99 (ms) | 3.343 | 4.352 |
| Throughput (req/s) | 480.725 | 358.090 |
| Loaded RSS (MB) | 247.2 | 271.516 |

### Memory stability

| Worker RSS (MB) | Small | Medium |
|---|---|---|
| Ready | 233.259 | 271.516 |
| After warmup | 242.778 | 281.199 |
| After 100 sequential | 244.662 | 283.804 |
| 500 into the next sequential batch | 245.170 | 284.492 |
| After 1,000 sequential | 245.088 | 284.934 |
| After concurrency 5 | 252.854 | 292.241 |
| After concurrency 10 | 262.373 | 301.859 |
| After concurrency 20 | 280.052 | 319.078 |
| After repeated concurrency 20 | 282.182 | 321.290 |
| Sampled peak | 282.313 | 321.733 |
| Ready to final growth | 48.923 | 49.775 |

Worker RSS rose most as concurrency increased, with smaller growth during the second batch at concurrency 20. Swap usage did not change between checkpoints. Both sampled peaks stayed under 1 GB. The two short high-concurrency batches do not establish long-run memory behavior.

## Validation and next steps

42 non-integration tests and all five integration cases passed. Ruff and strict mypy passed. TestClient and LightGBM emitted dependency deprecation warnings. The Medium sequential results meet the latency, error-rate, memory and parity targets. The next stage can build on the HTTP contract. Before setting a production concurrency limit, run a longer fixed-concurrency soak test on the deployment host and track worker RSS and tail latency.

Aggregate measurements: [Small](resource_usage/stage12_small.json) and [Medium](resource_usage/stage12_medium.json).
