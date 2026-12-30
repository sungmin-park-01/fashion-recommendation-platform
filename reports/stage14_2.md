# Stage 14.2. Prefect training pipeline orchestration

Stage 14.2 wraps the Stage 14.1 hybrid training, evaluation, bundle publication, and MLflow tracking workflow in a sequential local Prefect 3.8.1 flow. No recommendation algorithms, ranking features, Stage 11 serving bundles, `configs/data_*_temporal.yaml` pins, Dockerfiles, or API runtime dependencies were modified.

## Prefect architecture

- **Optional dependency isolation**: Reuses `prefect==3.8.1` and `mlflow==3.15.1` already locked in the `mlops` dependency group. `hm_recsys.orchestration.__init__` does not import Prefect, and `hm_recsys.cli` imports the orchestration module lazily inside `run-training-flow`.
- **Main-thread sequential execution**: All tasks are called directly inside the synchronous `@flow` (never `.submit()`), so both the flow and each task run on the main thread. This guarantees compatibility with `ResourceMonitor` (which installs a `SIGUSR1` handler) and prevents parallel memory spikes.
- **No heavy result serialization**: Every task sets `cache_policy=NONE` and `persist_result=False` and exchanges only lightweight strings, file paths, run/snapshot identifiers, and compact summary dicts. DataFrames and model objects never pass through Prefect result storage.
- **Local ephemeral execution**: Without `PREFECT_API_URL`, Prefect starts a temporary local server subprocess backed by project-local state (`PREFECT_HOME=.prefect`, `PREFECT_MEMO_STORE_PATH=.prefect/memo_store.toml`, `PREFECT_SERVER_ANALYTICS_ENABLED=false`). No cloud account, paid service, or always-on server is required.

## Flow and task design

`training_flow` (`hm-recsys-training`) runs seven tasks sequentially:

| # | Task | Responsibility | Retries |
|---:|---|---|---|
| 1 | `validate-config` | Loads YAML config, validates fixed-budget constraints (`validate_hybrid_config`), checks `experiment` and `data_mode` | `0` |
| 2 | `verify-or-prepare-snapshot` | `existing`: checks required manifests/splits and SHA-256 digests without opening `test.parquet`. `regenerate`: refuses to overwrite existing directories; otherwise calls `build_sample_snapshot(..., overwrite=False)` and `build_temporal_splits(..., overwrite=False)` then verifies | `0` |
| 3 | `train-selected-hybrid` | Wraps `run_selected_hybrid()` atomically (retrieval, ranking features, compact LightGBM training, and offline scoring) into `artifacts/<dataset>/hybrid/<uuid>/` | `0` |
| 4 | `evaluate-offline` | Validates that `extended/overall.csv` contains one `reranked` row with all six finite evaluation metrics | `0` |
| 5 | `build-bundle` | Wraps `build_model_bundle()` to publish a new immutable `v1-<source_run_id>` bundle after full offline-serving parity | `0` |
| 6 | `verify-bundle` | Re-runs `ModelBundle.load()`, confirms `source_run_id` and `snapshot_id`, and enforces `compared_users > 0`, `mismatch_users == 0`, and exact Top-10/Top-100 parity `1.0` from the build report | `0` |
| 7 | `log-to-mlflow` | Logs validated tags, params, metrics, stage durations, memory stats, and allowlisted artifacts to the explicit MLflow run ID | `2` (transient only) |

Keeping retrieval, feature generation, LightGBM training, and offline scoring inside `train-selected-hybrid` reuses the existing atomic temp-directory transaction in `run_selected_hybrid()` without duplicating pipeline code or persisting large intermediate Parquet paths across task boundaries. `evaluate-offline` validates and extracts summary metrics without re-running scoring.

## MLflow integration

To avoid global fluent active-run state across tasks, `src/hm_recsys/tracking/mlflow.py` adds explicit-run-ID client helpers:

- `start_or_resume_run()`: searches the target experiment for `tags.prefect_flow_run_id = '<id>'` and reuses that run if present, preventing duplicate MLflow runs if the same flow run ID is re-entered.
- `log_payload_to_run()`: enforces `validate_artifact_safety()` and logs tags, params (chunked ≤100), metrics (chunked ≤1,000), and allowlisted artifacts via `MlflowClient`.
- `record_failure_to_run()` / `finish_run()`: terminates the explicit run as `FAILED` (with `failure_stage`, `failure_type`, `failure_message`, optional `peak_rss_mb`) or `FINISHED`.

Every Prefect execution links `prefect_flow_run_id` and `prefect_flow_name` in MLflow tags (`orchestrator=prefect`, `data_mode`, `bundle_verified`, `serving_deployed=false`), writes `run_dir/mlflow_tracking.json` outside the sealed bundle, and emits a Prefect markdown artifact (`training-summary` or `training-failure`).

## Small and Medium execution results

All runs used `POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4` with Docker containers stopped (`docker ps` empty). Aggregate records are saved in [stage14_2_summary.json](resource_usage/stage14_2_summary.json).

| Run | Mode | Orchestrator | MLflow Run ID | Prefect Flow Run ID | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 | Parity |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Small B Extended (baseline) | `fresh_train` | `direct_cli` | `363c939c...` | — | `0.025323` | `0.009196` | `0.008555` | `0.032381` | `0.140100` | `0.929228` | `525/525` |
| Small B Extended (flow) | `existing` | `prefect` | `81afb35d...` | `53153d1e...` | `0.025323` | `0.009196` | `0.008555` | `0.032381` | `0.140100` | `0.929228` | `525/525` |
| Small B Extended (rerun) | `existing` | `prefect` | `79a8920f...` | `ffae2394...` | `0.025323` | `0.009196` | `0.008555` | `0.032381` | `0.140100` | `0.929228` | `525/525` |
| Small B Extended (`/tmp/hm_regen`) | `regenerate` | `prefect` | `7dfaf7fd...` | `c3d6d20c...` | `0.025323` | `0.009196` | `0.008555` | `0.032381` | `0.140100` | `0.929228` | `525/525` |
| Medium E Extended (baseline) | `fresh_train` | `direct_cli` | `bf39d01f...` | — | `0.041424` | `0.009664` | `0.008443` | `0.035866` | `0.022933` | `0.918976` | `2,119/2,119` |
| Medium E Extended (flow) | `existing` | `prefect` | `a0c6449a...` | `8df010be...` | `0.041424` | `0.009664` | `0.008443` | `0.035866` | `0.022933` | `0.918976` | `2,119/2,119` |

Every successful run reproduced the exact Stage 14.1 `bundle_ranker_sha256` (`db70d8698039b719e9c93d3fa83803f1b6605bf25ed18a47bad5d1a3dc1186e0` for Small; `23518e9d58662cb9c1e9c78ddeef2689474949e4046e5afcedf2f24c159652dc` for Medium) and `0.0` maximum feature and prediction errors. The isolated `regenerate` run in `/tmp/hm_regen` reproduced `snapshot_id = small_temporal-8b63d485e89d3ab4` identically. All 10 allowlisted artifacts were logged per `FINISHED` run with zero forbidden or `.parquet` files. `test.parquet` was never opened.

## Failure and retry handling

- Non-transient failures (`validate-config`, `verify-or-prepare-snapshot`, `train-selected-hybrid`, `evaluate-offline`, `build-bundle`, `verify-bundle`) run with `retries=0`.
- Only `log-to-mlflow` retries (up to 2 attempts, 2 s delay) and only when `_retry_if_transient()` matches `TimeoutError`, `ConnectionError`, or `"database is locked"`.
- Verified live failure runs (all exited non-zero, marked `FAILED` in both Prefect and MLflow, logged `0` artifacts):

| Case | Data mode | `failure_stage` | `failure_type` | MLflow Run ID |
|---|---|---|---|---|
| Missing config (`configs/does_not_exist.yaml`) | `existing` | `validate_config` | `FileNotFoundError` | `51339a1e...` |
| Invalid experiment (`--experiment INVALID_EXP`) | `existing` | `validate_config` | `ValueError` | Recorded (`FAILED`) |
| Missing gold directory (`/tmp/hm_missing_gold`) | `existing` | `verify_or_prepare_snapshot` | `FileNotFoundError` | Recorded (`FAILED`) |
| Existing snapshot with `--data-mode regenerate` | `regenerate` | `verify_or_prepare_snapshot` | `FileExistsError` | Recorded (`FAILED`) |

Following all four failures, rerunning the Small flow succeeded cleanly with a fresh run directory and bundle (`v1-9ba5d33d361d4dc39ff3ac98ab0f627b`).

## Model protection

SHA-256 digests verified before and after all baseline, flow, failure, and rerun executions were identical byte-for-byte:

- `artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c/manifest.json`: `7ff7dbec6ab2d6563b388e48f13c8e96da99d562e80bc9fed22f1ebb033e677d`
- `artifacts/model_bundle/medium_temporal/v1-6e16972a5cd84411bcacf45051ca2749/manifest.json`: `f4f728072e0fdc1020525c79c31f5e6d28e7887919761bc873c642cd24e10781`
- `configs/data_small_temporal.yaml`: `056ef7392220a9000a8de1be186fca92ffa75d475b7a62c93c51408c9e73cd5f`
- `configs/data_medium_temporal.yaml`: `4fb7e2373114a576f85686d99e88ea2f2bf931185a868fa3bd156949802f6944`

No automatic model deployment or serving-pin update was performed (`serving_deployed=false`).

## Memory usage and orchestration overhead

| Execution | CLI wall (s) | Flow total (s) | Process Peak RSS (MB) | Child Server Peak RSS (MB) | Swap increase (MB) |
|---|---:|---:|---:|---:|---:|
| Small `train-tracked` (Stage 14.1 report) | — | `8.966` | `657.293` | — | `0.0` |
| Small `train-tracked` (same-session) | `10.93` | — | `643.121` | — | `0.0` |
| Small `run-training-flow` (`existing`) | `20.87` | `14.183` | `743.703` | `259.834` | `0.0` |
| Small `run-training-flow` (rerun) | — | `14.413` | `770.900` | `227.541` | `0.0` |
| Small `run-training-flow` (`regenerate` in `/tmp`) | — | `11.913` | `1,678.115` | `206.504` | `0.0` |
| Medium `train-tracked` (Stage 14.1 report) | — | `46.179` | `1,202.700` | — | `0.0` |
| Medium `train-tracked` (same-session) | `48.20` | — | `1,248.182` | — | `0.0` |
| Medium `run-training-flow` (`existing`) | `57.22` | `53.180` | `1,325.072` | `227.295` | `0.0` |

Note: `flow_total_seconds` logged inside MLflow is captured just before `log-to-mlflow` (`14.128 s` Small, `53.116 s` Medium), while the returned JSON includes logging (`14.183 s` Small, `53.180 s` Medium).

Compared to same-session `train-tracked`:

- **Small overhead**: `+9.94 s` CLI wall time (temporary Prefect server startup + task engine overhead), `+100.581 MB` main process RSS, `+259.834 MB` ephemeral server child RSS.
- **Medium overhead**: `+9.02 s` CLI wall time, `+76.890 MB` main process RSS, `+227.295 MB` ephemeral server child RSS.
- All runs stayed well below the `4 GB` target (and `12 GB` hard limit) with `0.0 MB` swap growth.

### Stage durations (Medium `existing` flow)

| Stage | Seconds |
|---|---:|
| `validate_config` | `1.795` |
| `verify_or_prepare_snapshot` | `0.010` |
| `train_selected_hybrid` | `32.411` |
| `evaluate_offline` | `2.259` |
| `build_bundle` | `16.133` |
| `verify_bundle` | `0.053` |
| `log_to_mlflow` | `0.064` |

`validate_config` and `evaluate_offline` incurred ~1.8–2.3 s of Prefect task/Polars initialization overhead on first invocation.

### Local UI verification

- **Prefect UI (`127.0.0.1:4200`)**: Started in `2.14 s`; `GET /` HTTP `200`; `GET /api/health` returned `true`; `POST /api/flow_runs/filter` returned `8` runs (`4 COMPLETED`, `4 FAILED`); Medium flow (`8df010be...`) showed all `7` tasks `COMPLETED`; failed run (`7fbc5698...`) showed `validate-config` `FAILED`; `12` markdown artifacts (`training-summary`, `training-failure`) verified.
- **MLflow UI (`127.0.0.1:5055`)**: Started in `2.39 s`; `GET /` HTTP `200`; `16` total runs (`8` tagged `orchestrator=prefect`: `4 FINISHED`, `4 FAILED`); Medium run exposed `['bundle', 'evaluation', 'metadata', 'models']`.

Local state sizes after all experiments: `.prefect/` = `8.0 MB`, `mlflow/` = `95 MB`. Both are excluded by `.gitignore` and `.dockerignore`.

## Test and CI results

| Verification | Environment | Result |
|---|---|---|
| `pytest -m "not integration" -v` | `.venv` (`api` + `mlops`) | `67 passed, 6 deselected, 2 warnings` (`19.65 s`) |
| `pytest -m integration -v` | `.venv` (`api` + `mlops`) | `5 passed, 1 skipped, 67 deselected, 1 warning` (`29.44 s`) |
| `ruff check .` | `.venv` (`api` + `mlops`) | Passed |
| `mypy src` | `.venv` (`api` + `mlops`) | Passed (`43` source files) |
| API-only CI simulation (`uv sync --locked --group api --offline`) | `/tmp/hm-api-venv` | `UV_EXPORT_ISOLATION_OK`, `API_ENV_ISOLATION_OK` (`importlib.metadata`), `ruff` passed, `mypy src` passed (`43` files), unit `57 passed, 1 skipped` (MLflow/Prefect tests skipped), integration `5 passed, 1 skipped` |
| Workflow lint (`actionlint-py`) | `.github/workflows/ci.yml` | Passed (`ACTIONLINT_OK`, jobs: `test`, `mlops`, `docker`) |

`.github/workflows/ci.yml` keeps the `test` and `docker` jobs, adds API dependency-isolation verification (`uv export` grep + `importlib.metadata.distributions()` check) and integration tests to `test`, and adds a separate `mlops` job installing `--group api --group mlops` to run Ruff, mypy, and tests without large model training.

**Remote CI status**: Because no commit, push, or PR was performed, GitHub Actions has **not** been executed on `ubuntu-latest` (`linux/amd64`).

## Reproduction commands

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4

# Run sequential training flows (uses existing verified temporal snapshot by default)
uv run --group mlops hm-recsys run-training-flow --config configs/data_small_temporal.yaml
uv run --group mlops hm-recsys run-training-flow --config configs/data_medium_temporal.yaml

# Inspect Prefect UI (uses project-local state in .prefect/)
PREFECT_HOME="$PWD/.prefect" \
PREFECT_MEMO_STORE_PATH="$PWD/.prefect/memo_store.toml" \
PREFECT_SERVER_ANALYTICS_ENABLED=false \
uv run --group mlops prefect server start --host 127.0.0.1 --port 4200

# Inspect linked MLflow runs and artifacts
uv run --group mlops mlflow ui \
  --backend-store-uri sqlite:///mlflow/mlflow.db \
  --default-artifact-root ./mlflow/artifacts \
  --host 127.0.0.1 --port 5050
```

## Limitations

- Execution uses Prefect's ephemeral local server (`~227–260 MB` child RSS and `~9–10 s` startup/orchestration overhead per CLI call). A persistent local server would amortize startup cost across runs.
- `regenerate` mode strictly refuses to overwrite existing snapshot or split directories; rebuilding in place requires writing to a new dataset path or explicit user-approved cleanup.
- `build-bundle` already runs full `compare_reference()` parity; `verify-bundle` checks `ModelBundle.load()`, manifest linkage, and the build report's parity summary rather than replaying all users twice.
- Automated deployment, Prefect schedules/deployments, Prometheus metrics, and event ingestion remain deferred to later stages.
