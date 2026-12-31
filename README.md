# H&M Recommendation System Platform

A memory-bounded recommendation-system portfolio project using Polars, implicit ALS,
LightGBM ranking, FastAPI, Docker, PostgreSQL, MLflow, Prefect, and Prometheus.

## Required raw data

Place only these files in `data/raw/` for the first data pipeline:

- `articles.csv`
- `customers.csv`
- `transactions_train.csv`

H&M product images and `sample_submission.csv` are not needed for the initial collaborative-filtering pipeline.

## Local setup on macOS

```bash
brew install libomp
curl -LsSf https://astral-sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || true

cd hm-recsys-platform
./scripts/bootstrap.sh
```

Then open the repository root in VS Code and select `.venv/bin/python` as the interpreter.

## Dependency groups

```bash
uv sync                 # core modeling + development tools
uv sync --group api     # FastAPI, PostgreSQL, Prometheus client
uv sync --group mlops   # MLflow and Prefect; install later
uv sync --group notebook # Jupyter; optional
uv sync --all-groups    # not recommended on a 24 GB laptop during normal work
```

## Validation commands

```bash
uv run hm-recsys check
uv run --group api pytest -m "not integration" -v
uv run --group api pytest -m integration -v
uv run --group api ruff check .
uv run --group api mypy src
docker compose config -q
```

To verify a running Docker container against the pinned Stage 11 validation audience:

```bash
DOCKER_API_URL=http://127.0.0.1:8000 DOCKER_API_SCALE=medium \
  uv run --group api pytest -m integration tests/integration/test_recommendation_api.py -k test_docker_api_parity -v
```

To run the CI synthetic smoke test locally against a built image:

```bash
uv run --group api python scripts/smoke_docker.py --image hm-recsys-api:local
```

## Recommendation API (local)

Run from the project root with the Stage 11 Medium E Extended bundle installed. The API resolves the pinned version from `configs/data_medium_temporal.yaml`. To serve Small B Extended, set the optional override before starting the process.

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
# Optional:
# export MODEL_BUNDLE_DIR=artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c
uv run --group api uvicorn hm_recsys.api.main:app --workers 1
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or run these requests in another shell.

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/ready
curl -sS http://127.0.0.1:8000/model-info
curl -sS 'http://127.0.0.1:8000/recommendations/stage12-example?k=1'
curl -sS 'http://127.0.0.1:8000/similar-items/0108775015?k=1'
```

The recommendation endpoint accepts up to 10 items and supports new users. Similar-item lookup accepts up to 50 neighbors. Both default to 10. See the [Stage 12 report](reports/stage12.md) for response examples, parity results and benchmark commands.

## Docker

Recommended Docker Desktop settings: 6 GB memory and 1–2 GB swap. Container limits are 2 GB for `api` and 1 GB for `postgres`.

### 1. Environment variables

```bash
cp .env.example .env
# Edit .env and set a local POSTGRES_PASSWORD (never commit .env)
```

Key variables:

- `API_PORT` (default `8000`, bound to `127.0.0.1`)
- `HOST_MODEL_BUNDLE_DIR`: host path mounted read-only to `/app/model_bundle`
  - Medium default: `./artifacts/model_bundle/medium_temporal/v1-6e16972a5cd84411bcacf45051ca2749`
  - Small override: `./artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c`
- `MODEL_BUNDLE_DIR` (default `/app/model_bundle`)
- `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`

### 2. Start and stop

```bash
docker compose config
docker compose up --build api postgres
```

Switch to the Small bundle without editing `.env`:

```bash
HOST_MODEL_BUNDLE_DIR=./artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c \
  docker compose up -d --force-recreate api
```

Stop containers (named volume `postgres_data` is preserved):

```bash
docker compose down
```

### 3. Verify API and PostgreSQL

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/ready
curl -sS http://127.0.0.1:8000/model-info
curl -sS 'http://127.0.0.1:8000/recommendations/stage12-example?k=1'
curl -sS 'http://127.0.0.1:8000/similar-items/0108775015?k=1'

# PostgreSQL is internal-only on the Compose network (no host port 5432 exposure)
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT 1;"'
```

See the [Stage 13 report](reports/stage13.md) for image size, container memory breakdown, local vs Docker benchmarks, and CI details.

## MLflow experiment tracking

MLflow is installed only through the optional `mlops` dependency group, keeping the API Docker image unaffected.

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
uv sync --locked --group api --group mlops

# Import existing verified Stage 11 baselines (tagged run_mode=imported_existing)
uv run --group api --group mlops hm-recsys log-existing-run --config configs/data_small_temporal.yaml
uv run --group api --group mlops hm-recsys log-existing-run --config configs/data_medium_temporal.yaml

# Run fresh tracked training and build a new immutable candidate bundle (tagged run_mode=fresh_train)
uv run --group api --group mlops hm-recsys train-tracked --config configs/data_small_temporal.yaml
uv run --group api --group mlops hm-recsys train-tracked --config configs/data_medium_temporal.yaml

# Launch local MLflow UI (no server required during training)
uv run --group api --group mlops mlflow ui \
  --backend-store-uri sqlite:///mlflow/mlflow.db \
  --default-artifact-root ./mlflow/artifacts \
  --host 127.0.0.1 --port 5050
```

Defaults are configured under `mlflow:` in `configs/base.yaml` and can be overridden with `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT`, and `MLFLOW_EXPERIMENT_NAME` or CLI flags. Local `mlflow/` data is Git-ignored and excluded from Docker builds. See the [Stage 14.1 report](reports/stage14_1.md) for details.

## Prefect training pipeline orchestration

Prefect is also installed only through the optional `mlops` dependency group and runs locally without any cloud account or always-on server.

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4

# Uses existing verified temporal snapshot by default (--data-mode existing)
uv run --group mlops hm-recsys run-training-flow --config configs/data_small_temporal.yaml
uv run --group mlops hm-recsys run-training-flow --config configs/data_medium_temporal.yaml

# Build snapshot/splits only into non-existent paths (never overwrites existing snapshots)
uv run --group mlops hm-recsys run-training-flow --config <custom_config.yaml> --data-mode regenerate

# Launch local Prefect UI backed by project-local .prefect/
PREFECT_HOME="$PWD/.prefect" \
PREFECT_MEMO_STORE_PATH="$PWD/.prefect/memo_store.toml" \
PREFECT_SERVER_ANALYTICS_ENABLED=false \
uv run --group mlops prefect server start --host 127.0.0.1 --port 4200
```

Each flow run links its `prefect_flow_run_id` and `mlflow_run_id` (tagged `orchestrator=prefect` in MLflow UI) and writes `mlflow_tracking.json` inside the new hybrid run directory without touching existing serving bundles. Local `.prefect/` state is Git-ignored and excluded from Docker builds. See the [Stage 14.2 report](reports/stage14_2.md) for architecture, failure handling, overhead measurements, and CI details.

## Prometheus service monitoring

Run the API together with Prometheus (without needing PostgreSQL, MLflow, or Prefect):

```bash
docker compose up -d --build api prometheus
```

- Prometheus UI: `http://127.0.0.1:9090` (Targets: `Status -> Target health`, PromQL: `Query`)
- Raw API metrics: `curl -sS http://127.0.0.1:8000/metrics | head -n 40`

Generate sample normal, cold-user fallback, validation-error, and unmatched-route requests:

```bash
curl -sS 'http://127.0.0.1:8000/recommendations/stage14-example?k=3'
curl -sS 'http://127.0.0.1:8000/recommendations/stage14-example?k=0'   # 422 validation_error
curl -sS 'http://127.0.0.1:8000/does-not-exist/probe'                  # 404 unmatched
```

Wait 15 seconds for the next scrape, then run these PromQL expressions in the UI:

```promql
sum(http_requests_total)
sum(rate(http_requests_total[1m])) or vector(0)
(sum(rate(http_requests_total{status_code=~"5.."}[5m])) or vector(0)) / clamp_min(sum(rate(http_requests_total[5m])), 1e-9)
(sum(rate(http_request_duration_seconds_sum{endpoint="/recommendations/{user_id}"}[5m])) / clamp_min(sum(rate(http_request_duration_seconds_count{endpoint="/recommendations/{user_id}"}[5m])), 1e-9)) or vector(0)
histogram_quantile(0.95, sum(rate(recommendation_duration_seconds_bucket[5m])) by (le))
(sum(recommendation_fallback_total) or vector(0)) / clamp_min(sum(recommendation_requests_total), 1)
model_loaded
process_resident_memory_bytes{job="hm-recsys-api"}
```

Stop monitoring services (preserves `prometheus_data` volume):

```bash
docker compose down
```

See the [Stage 14.3 report](reports/stage14_3.md) for metric definitions, histogram buckets, benchmarks, privacy verification, and CI details.

## Final held-out test evaluation

Evaluate the frozen Stage 11 serving bundles (and optional pre-test refreshed sensitivity check) on held-out `test.parquet` (`2020-09-09..2020-09-22`) without retraining or modifying serving pins:

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_small_temporal.yaml --protocol frozen_serving_bundle
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_medium_temporal.yaml --protocol frozen_serving_bundle
uv run --no-sync hm-recsys evaluate-final-test --config configs/data_medium_temporal.yaml --protocol pre_test_refreshed
```

Aggregate CSVs are written under `reports/stage15_1/` and logged to MLflow experiment `hm-recsys-final-evaluation`. See the [Stage 15.1 report](reports/stage15_1.md) for full results, bootstrap confidence intervals, failure analysis, and limitations.

## Memory rules

- Normal target: 8–10 GB for the project
- Warning: 10–12 GB
- Reduce workload: 12–14 GB
- Abort the experiment: above 14 GB or sustained red memory pressure
- Run the API with one worker because every worker can load another model copy
