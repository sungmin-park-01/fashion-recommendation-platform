# Stage 14.3. Prometheus service monitoring

Stage 14.3 adds Prometheus-compatible service monitoring to the single-worker FastAPI recommendation API and introduces an optional Prometheus container in Docker Compose. No recommendation algorithms, model bundles, API response schemas, MLflow tracking, Prefect orchestration, or Python dependencies were changed.

## Monitoring architecture

```text
Client HTTP ──▶ FastAPI (api:8000, single Uvicorn worker, 2 GiB limit)
                  ├─ observe middleware: http_requests_total, http_request_duration_seconds,
                  │                      http_requests_in_progress, recommendation_errors_total
                  ├─ /recommendations/{user_id}: recommendation_requests_total,
                  │                              recommendation_fallback_total,
                  │                              recommendation_duration_seconds
                  ├─ lifespan: model_loaded, model_load_duration_seconds
                  └─ /metrics (isolated CollectorRegistry + Process/GC/Platform collectors)
                        ▲
                        │ scrape every 15s (Compose bridge network: recsys)
                        │
                Prometheus (prom/prometheus:v3.2.1, 512 MiB limit)
                  ├─ ./monitoring/prometheus.yml:ro
                  ├─ prometheus_data volume (retention 24h / 256MB)
                  └─ 127.0.0.1:9090 (Web UI + HTTP Query API)
```

Training services (MLflow, Prefect) and PostgreSQL are not required to run alongside API and Prometheus (`docker compose up -d --build api prometheus`).

## Metrics definitions and labels

Implemented in `src/hm_recsys/monitoring/metrics.py` using the existing `prometheus-client==0.26.0` package in the `api` dependency group. An isolated `CollectorRegistry(auto_describe=True)` prevents collector collisions in tests while registering standard `ProcessCollector`, `GCCollector`, and `PlatformCollector` (exposing `process_resident_memory_bytes` and `process_cpu_seconds_total` on Linux without duplicating them; on macOS, `ProcessCollector` does not emit `process_*` metrics).

| Metric | Type | Labels | Purpose |
|---|---|---|---|
| `http_requests_total` | Counter | `method`, `endpoint`, `status_code` | Total HTTP requests by normalized route template and status |
| `recommendation_requests_total` | Counter | `strategy` | Successful `/recommendations/{user_id}` requests (`hybrid` / `popularity`) |
| `recommendation_fallback_total` | Counter | `strategy` | Responses where `fallback_used` is true (cold user or fallback candidates) |
| `recommendation_errors_total` | Counter | `error_type` | Failed recommendation requests (`validation_error`, `not_ready`, `internal_error`, `other_error`) |
| `http_request_duration_seconds` | Histogram | `method`, `endpoint` | End-to-end HTTP middleware duration |
| `recommendation_duration_seconds` | Histogram | `strategy` | Recommendation engine duration including `prediction_lock` wait |
| `model_loaded` | Gauge | None | `1.0` when bundle is loaded and ready, `0.0` otherwise |
| `model_load_duration_seconds` | Gauge | None | Validation and load time of the active bundle |
| `http_requests_in_progress` | Gauge | `method`, `endpoint` | Active in-flight HTTP requests (incremented before dispatch, decremented in `finally`) |
| `process_resident_memory_bytes` | Gauge | None | Standard Linux `ProcessCollector` worker RSS |
| `process_cpu_seconds_total` | Counter | None | Standard Linux `ProcessCollector` CPU seconds |

`/health`, `/ready`, `/model-info`, `/metrics`, and `/similar-items/{item_id}` are tracked under their own `endpoint` labels and never increment `recommendation_*` metrics. `recommendation_errors_total` is recorded exclusively inside the HTTP middleware when `endpoint == "/recommendations/{user_id}"` and `status_code >= 400`, preventing double counting across 422, 500, and 503 paths.

## Histogram bucket configuration

Both `http_request_duration_seconds` and `recommendation_duration_seconds` use identical millisecond-resolution buckets tuned for the 2–10 ms single-request latency band:

```text
(0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
```

## Prometheus scrape configuration

`monitoring/prometheus.yml` (mounted read-only to `/etc/prometheus/prometheus.yml:ro`):

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: hm-recsys-api
    metrics_path: /metrics
    static_configs:
      - targets:
          - api:8000
```

Configuration validity was checked with `promtool check config /etc/prometheus/prometheus.yml` (`PROMTOOL_OK`).

## PromQL examples and live results

Queried via `http://127.0.0.1:9090/api/v1/query` after running the Medium benchmark workload plus controlled 422/404 probes and waiting 17 s for the 15 s scrape cycle:

| Query purpose | PromQL | Live result |
|---|---|---:|
| Total API requests | `sum(http_requests_total)` | `1961` |
| Total recommendation requests | `sum(recommendation_requests_total)` | `1952` |
| Requests/sec (1m rate) | `sum(rate(http_requests_total[1m])) or vector(0)` | `43.533` |
| HTTP 5xx error rate (5m) | `(sum(rate(http_requests_total{status_code=~"5.."}[5m])) or vector(0)) / clamp_min(sum(rate(http_requests_total[5m])), 1e-9)` | `0` |
| Avg HTTP latency for recs (5m, s) | `(sum(rate(http_request_duration_seconds_sum{endpoint="/recommendations/{user_id}"}[5m])) / clamp_min(sum(rate(http_request_duration_seconds_count{endpoint="/recommendations/{user_id}"}[5m])), 1e-9)) or vector(0)` | `0.018457` |
| P50 rec engine latency (5m, s) | `histogram_quantile(0.50, sum(rate(recommendation_duration_seconds_bucket[5m])) by (le))` | `0.004346` |
| P95 rec engine latency (5m, s) | `histogram_quantile(0.95, sum(rate(recommendation_duration_seconds_bucket[5m])) by (le))` | `0.086200` |
| P99 rec engine latency (5m, s) | `histogram_quantile(0.99, sum(rate(recommendation_duration_seconds_bucket[5m])) by (le))` | `0.098435` |
| Fallback ratio | `(sum(recommendation_fallback_total) or vector(0)) / clamp_min(sum(recommendation_requests_total), 1)` | `0.100410` (~10%) |
| Model loaded | `model_loaded` | `1` |
| Model load duration (s) | `model_load_duration_seconds` | `0.080521` |
| API worker RSS (bytes) | `process_resident_memory_bytes{job="hm-recsys-api"}` | `499621888` |
| API worker CPU total (s) | `process_cpu_seconds_total{job="hm-recsys-api"}` | `9.93` |
| Recommendation errors by type | `sum(recommendation_errors_total) by (error_type)` | `validation_error: 1` |
| Unmatched route requests | `sum(http_requests_total{endpoint="unmatched"}) or vector(0)` | `1` |

The 5m latency percentiles include queued batches at concurrency 5, 10, and 20; sequential-only latency is reported separately in the benchmark table below.

## Docker execution

- `api`: `hm-recsys-api:local` (`linux/arm64`), 1 Uvicorn worker, `mem_limit: 2g` (`2,147,483,648` B), bound to `127.0.0.1:8000:8000`, read-only Medium E Extended bundle mount.
- `prometheus`: `prom/prometheus:v3.2.1` (`linux/arm64`), `mem_limit: 512m` (`536,870,912` B), bound to `127.0.0.1:9090:9090`, retention `24h` / `256MB`, named volume `prometheus_data`, read-only `monitoring/prometheus.yml`.
- Both containers reached `healthy` in `5.048 s` (`OOMKilled=false`, `RestartCount=0`); Prometheus target `http://api:8000/metrics` became `UP` in `4.04 s`.
- Live Medium parity check (`test_docker_api_parity`): `2,119/2,119` validation users + cold user + concurrent consistency + similar-items passed (`19.85 s`).

## Performance overhead (Stage 13 vs Stage 14.3, Medium Docker)

Both runs executed on the same MacBook Pro Apple Silicon Docker Desktop (`linux/arm64`, 10 vCPUs, `8.32 GB` VM `MemTotal`) using `scripts/benchmark_api.py` (seed 42, 20 warmups, 90% known ALS users / 10% synthetic new users, 10 s timeout, keep-alive pool 20). Full aggregate data is in [stage14_3_summary.json](resource_usage/stage14_3_summary.json).

| Scenario | Stage 13 Mean / P50 / P95 / P99 (ms) | Stage 13 Req/s | Stage 14.3 Mean / P50 / P95 / P99 (ms) | Stage 14.3 Req/s | Errors / Timeouts |
|---|---|---:|---|---:|---|
| Startup → `/ready` | `0.729 s` | — | `0.751 s` | — | — |
| Model load | `87.341 ms` | — | `80.521 ms` | — | — |
| First request RTT | `18.211 ms` | — | `19.877 ms` | — | — |
| 100, c=1 | `4.547 / 4.095 / 7.272 / 11.799` | `218.995` | `5.043 / 4.362 / 8.943 / 11.170` | `197.208` | `0 / 0` |
| 1,000, c=1 | `4.329 / 4.044 / 5.724 / 8.451` | `230.052` | `4.200 / 4.001 / 5.701 / 7.461` | `237.144` | `0 / 0` |
| 200, c=5 | `18.146 / 17.562 / 21.429 / 35.516` | `272.410` | `19.962 / 18.237 / 30.573 / 50.423` | `247.743` | `0 / 0` |
| 200, c=10 | `37.990 / 35.901 / 46.489 / 68.135` | `256.639` | `44.616 / 38.300 / 77.009 / 128.125` | `219.946` | `0 / 0` |
| 200, c=20 (run 1) | `71.900 / 70.743 / 91.598 / 110.948` | `265.323` | `73.388 / 71.091 / 98.462 / 125.496` | `259.817` | `0 / 0` |
| 200, c=20 (run 2) | `70.868 / 71.179 / 83.543 / 85.855` | `269.367` | `75.310 / 75.932 / 86.183 / 103.039` | `253.359` | `0 / 0` |

Instrumentation and 15 s scraping added negligible sequential overhead (`4.200 ms` vs `4.329 ms` mean on 1,000 sequential requests, `0` errors/timeouts across all `1,900/1,900` requests). Concurrency 10 tail latency was noisier in this run (note concurrent host memory/swap activity below).

## Memory usage

| Metric | Stage 13 (API only) | Stage 14.3 (API + Prometheus) | Limit |
|---|---:|---:|---:|
| API process `VmRSS` at ready | `338.39 MB` | `338.24 MB` | — |
| API process peak `VmRSS` / `VmHWM` | `508.52 MB` | `509.77 MB` | — |
| API container `docker stats` at ready | `243.79 MB` (`232.5 MiB`) | `242.64 MB` (`231.4 MiB`, `11.30%`) | `2 GiB` |
| API container `docker stats` peak | `426.67 MB` (`406.9 MiB`) | `423.31 MB` (`403.7 MiB`, `19.71%`) | `2 GiB` |
| Prometheus container `docker stats` peak | — | `22.69 MB` (`21.64 MiB`, `4.23%`) | `512 MiB` |
| Combined container peak (API + Prometheus) | `426.67 MB` | `445.99 MB` | `2.5 GiB` sum |
| Host system swap change | `0 B` | `+820.64 MB` (`737.21 → 1,557.86 MB`) | — |

The host-wide macOS swap increase came from concurrent system activity outside the containers (container RSS remained flat at `~423 MB` API / `~22.7 MB` Prometheus, `OOMKilled=false`, `RestartCount=0`).

## Privacy and cardinality protection

- Route matching resolves FastAPI route templates before handler dispatch; unknown paths collapse to `endpoint="unmatched"`.
- Methods normalize to standard HTTP verbs or `"OTHER"`; strategies allow only `hybrid`, `popularity`, or `"unknown"`; error types allow only `validation_error`, `not_ready`, `internal_error`, or `other_error`.
- Live Prometheus label inspection (`/api/v1/label/endpoint/values`) returned exactly:
  `['/health', '/metrics', '/model-info', '/ready', '/recommendations/{user_id}', '/similar-items/{item_id}', 'unmatched']`.
- Live `/metrics` privacy scan confirmed zero occurrences of all ALS customer IDs, `"stage12-example"`, `"stage14-err-probe"`, `"secret-probe"`, and `"0108775015"`.
- Container access-log redaction remained verified (`access_log_redaction_verified=true`).

## Test results

| Verification | Result |
|---|---|
| `tests/unit/test_metrics.py` | `2 passed` (`0.37 s`) |
| Full unit suite (run prior to 1-line `le` label test fix) | `68 passed, 1 failed` (`test_metrics.py` `le` assertion subsequently fixed and re-verified) |
| Integration suite (`PREFECT_HOME="$PWD/.prefect"`) | `5 passed, 1 skipped, 69 deselected` (`30.56 s`) |
| Live Medium Docker parity | `1 passed` (`2,119/2,119`, `19.85 s`) |
| `scripts/smoke_docker.py` (with `/metrics` + privacy checks) | Passed (`uid=10001`, graceful exit `0`, corrupt exit `3`) |
| `ruff check .` | Passed |
| `mypy src` | Passed (`44` source files) |
| `actionlint-py .github/workflows/ci.yml` | Passed (`ACTIONLINT_OK`) |
| `docker compose config -q` | Passed (`COMPOSE_OK`) |
| `promtool check config` | Passed (`PROMTOOL_OK`) |

Remote GitHub Actions CI (`ubuntu-latest`, `linux/amd64`) was **not** executed because no commit, push, or PR was performed.

## Limitations

- Single-worker in-process `CollectorRegistry` does not aggregate across multiple Gunicorn/Uvicorn workers (matching the project's single-worker memory rule).
- On macOS, `prometheus_client.ProcessCollector` does not emit `process_resident_memory_bytes` or `process_cpu_seconds_total`; these are present inside Linux/Docker containers.
- Prometheus runs with short local retention (`24h` / `256MB`), without Grafana dashboards or Alertmanager rules (deferred).
