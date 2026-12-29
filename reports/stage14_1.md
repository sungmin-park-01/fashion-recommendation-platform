# Stage 14.1. MLflow experiment tracking

Stage 14.1 integrates local SQLite-backed MLflow experiment tracking into the existing H&M hybrid training, evaluation, and model-bundle pipeline without modifying any recommendation algorithm, ranking feature definition, existing Stage 11 serving bundle, or the API Docker image.

## Implementation overview

- **Optional dependency isolation**: Uses the existing `mlops` dependency group (`mlflow==3.15.1` locked in `uv.lock`) without touching `pyproject.toml`, `uv.lock`, or `Dockerfile`. The API runtime never imports `mlflow`.
- **Single-configuration training reuse**: Added `run_selected_hybrid()` in `src/hm_recsys/pipelines/hybrid.py` reusing `prepare()`, `datasets()`, and `train_and_score()` so individual selected configurations (`B` Extended for Small, `E` Extended for Medium) can be trained and evaluated without re-running all A–E ablations. A baseline-existence guard in `candidate_stats()` preserves full Stage 10.2 behavior whenever `A` is present.
- **Tracking package (`src/hm_recsys/tracking/mlflow.py`)**: Lazily imports `mlflow` via `importlib.import_module("mlflow")`, resolves configurable SQLite/artifact URIs, extracts real parameters/metrics/metadata from run and bundle outputs, enforces a strict artifact safety allowlist/denylist, records `FAILED` status on exceptions, and links each MLflow run ID to a newly built immutable candidate bundle without overwriting existing serving bundles.
- **CLI entry points (`src/hm_recsys/cli.py`)**: Added `hm-recsys train-tracked` (fresh training + candidate bundle build + MLflow logging) and `hm-recsys log-existing-run` (imports validated Stage 10.2/11 baselines tagged as `imported_existing`).

## MLflow architecture

```text
configs/data_*_temporal.yaml (+ configs/base.yaml mlflow defaults)
  ├─▶ hm-recsys log-existing-run ──▶ ModelBundle.load() (existing bundle)
  └─▶ hm-recsys train-tracked    ──▶ run_selected_hybrid() ──▶ build_model_bundle() (new version)
                                             │                         │
                                             └───────────┬─────────────┘
                                                         ▼
                                    src/hm_recsys/tracking/mlflow.py
                                      • validate_artifact_safety()
                                      • extract_tracking_payload()
                                      • sqlite:///mlflow/mlflow.db
                                      • file://.../mlflow/artifacts
                                      • status: FINISHED / FAILED
                                                         │
                                                         ▼
                                    mlflow ui (local browser / REST inspection)
```

No MLflow server is required during training or import. The UI connects directly to the local SQLite database and artifact directory after runs complete.

## Tracking and artifact storage

Default configuration in `configs/base.yaml`:

```yaml
mlflow:
  tracking_uri: sqlite:///mlflow/mlflow.db
  artifact_root: mlflow/artifacts
  experiment_name: hm-recsys-hybrid
```

Override precedence is: explicit CLI option > environment variable (`MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT`, `MLFLOW_EXPERIMENT_NAME`) > YAML config. Relative `sqlite:///` paths and relative `artifact_root` paths resolve against `PROJECT_ROOT`.

Both `.gitignore` (`mlflow/`) and `.dockerignore` (`mlflow`) exclude local tracking data and artifacts from Git and Docker build contexts. Measured local storage after six tracked runs (four `FINISHED`, two `FAILED`) was `43 MB` total (`980 KB` for `mlflow/mlflow.db` and `42 MB` for `mlflow/artifacts`).

### Artifact safety

`validate_artifact_safety()` explicitly blocks raw transactions, validation ground truth, and customer-ID-bearing files (including any `.parquet` file, `users.parquet`, `interactions.npz`, `per_user.parquet`, `validation_predictions.parquet`, `reranked_recommendations.parquet`, `truth.parquet`, `labels.parquet`, `test.parquet`, `evaluation_users.parquet`, `customers.csv`, and `transactions_train.csv`).

Each `FINISHED` run logs exactly 10 artifacts:

- `models/als/als.npz`
- `models/item_to_item/neighbors.npz`
- `models/ranker/model.txt`
- `models/ranker/feature_schema.json`
- `bundle/manifest.json`
- `bundle/provenance.json`
- `evaluation/overall.csv`
- `evaluation/segments.csv`
- `evaluation/feature_importance.csv`
- `metadata/experiment_config.json` (sanitized config, snapshot, cutoff, validation period, Git commit, model version, and `run_mode`)

No validation truth, test-split file (`test.parquet`), or customer-level recommendation output is logged to MLflow.

## Recorded parameters and metrics

All values are read directly from the actual run and bundle metadata files (`manifest.json`, `model_metadata.json`, `overall.csv`, `resource_usage.json`, and bundle build reports); none are hardcoded.

- **Metadata tags**: `dataset_name`, `dataset_scale`, `snapshot_id`, `training_cutoff`, `train_label_cutoff`, `validation_period`, `git_commit`, `git_dirty`, `model_version`, `bundle_version`, `source_run_id`, `source_experiment`, `run_mode` (`imported_existing` vs `fresh_train`), `serving_deployed` (`false`), `bundle_ranker_sha256`, `random_seed`.
- **Parameters**: `als.*` (factors, regularization, alpha, iterations, candidate_k, random_state, num_threads), `item_to_item.*` (top_k_neighbors, candidates_per_user, block_size), `hybrid.*` (candidate_k, source_k, rrf_k, batch_size, weights.*), `lgbm.*` (all LightGBM hyperparameters + `best_iteration`), `ranking.feature_count`, `reranking.*`, `dataset.*`, `model.*`, `random_seed`.
- **Metrics**:
  - Final (`reranked`): `recall_at_100`, `recall_at_10`, `ndcg_at_10`, `hit_rate_at_10`, `coverage_at_10`, `diversity_at_10`
  - Pre-rerank stages: `retrieval_*` and `lightgbm_*` counterparts
  - Validation parity: `parity_compared_users`, `parity_mismatch_users`, `parity_exact_top10_rate`, `parity_exact_top100_rate`, `parity_max_abs_feature_error`, `parity_max_abs_prediction_error`
  - Runtime & resources: `training_pipeline_seconds`, `training_seconds`, `bundle_build_seconds`, `total_elapsed_seconds`, `peak_rss_mb`, `max_system_swap_increase_mb`, `bundle_component_mb`

## Small and Medium validation results

Experiment: `hm-recsys-hybrid` (ID `1`), `training_cutoff=2020-08-26`, `validation_period=2020-08-26..2020-09-09`, `git_commit=344940a90578f61c23302372558ec9d3bf3e6ad4`. Aggregate summary JSON is saved in [stage14_1_summary.json](resource_usage/stage14_1_summary.json).

| Run name | Mode | Status | Snapshot ID | Model version | R@100 | R@10 | NDCG@10 | Hit@10 | Cov@10 | Div@10 | Parity |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `small_temporal-imported-e1078231` | `imported_existing` | `FINISHED` | `small_temporal-8b63d485e89d3ab4` | `small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c` | `0.025323` | `0.009196` | `0.008555` | `0.032381` | `0.140100` | `0.929228` | `525/525` (`0.0` err) |
| `small_temporal-B-fresh` | `fresh_train` | `FINISHED` | `small_temporal-8b63d485e89d3ab4` | `small_temporal/v1-94c35be90c7540f093754d6ed1108de9` | `0.025323` | `0.009196` | `0.008555` | `0.032381` | `0.140100` | `0.929228` | `525/525` (`0.0` err) |
| `medium_temporal-imported-6e16972a` | `imported_existing` | `FINISHED` | `medium_temporal-56a3187b2c28b56e` | `medium_temporal/v1-6e16972a5cd84411bcacf45051ca2749` | `0.041424` | `0.009664` | `0.008443` | `0.035866` | `0.022933` | `0.918976` | `2,119/2,119` (`0.0` err) |
| `medium_temporal-E-fresh` | `fresh_train` | `FINISHED` | `medium_temporal-56a3187b2c28b56e` | `medium_temporal/v1-a2b22fb3a7a84860bb2c9db13867caa9` | `0.041424` | `0.009664` | `0.008443` | `0.035866` | `0.022933` | `0.918976` | `2,119/2,119` (`0.0` err) |

Both fresh runs reproduced the exact Stage 10.2/11 `ranker_sha256` digests and all validation metrics identically:

- Small B Extended `bundle_ranker_sha256`: `db70d8698039b719e9c93d3fa83803f1b6605bf25ed18a47bad5d1a3dc1186e0`
- Medium E Extended `bundle_ranker_sha256`: `23518e9d58662cb9c1e9c78ddeef2689474949e4046e5afcedf2f24c159652dc`

`test.parquet` was never opened during any run.

## Model version management

- Every training run allocates a unique hybrid run ID (`uuid4().hex`) and publishes a new immutable candidate bundle (`v1-<source_run_id>`), leaving existing bundles untouched.
- For fresh runs, `run_dir/mlflow_tracking.json` (stored outside the sealed bundle) records the bidirectional mapping between `mlflow_run_id`, `source_run_id`, `model_version`, and `bundle_dir`.
- Existing Stage 11 serving bundles and YAML pins (`serving.source_run_id`) remain completely decoupled from MLflow training (`serving_deployed="false"`).
- SHA-256 verification before and after all experiments confirmed zero changes to:
  - `artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c/manifest.json` (`7ff7dbec...e677d`)
  - `artifacts/model_bundle/medium_temporal/v1-6e16972a5cd84411bcacf45051ca2749/manifest.json` (`f4f72807...10781`)
  - `configs/data_small_temporal.yaml` (`056ef739...cd5f`)
  - `configs/data_medium_temporal.yaml` (`4fb7e237...6944`)

## Failure handling

When an exception occurs during `run_tracked_training()` or `track_existing_run()`, the wrapper tags `run_status=FAILED`, `failure_type`, and truncated `failure_message`, logs partial `peak_rss_mb` if captured, explicitly calls `mlflow.end_run(status="FAILED")`, and re-raises without modifying any serving bundle.

Two real `FAILED` runs were verified in SQLite:

| Run ID | Run name | Failure type | Artifacts | Cause |
|---|---|---|---|---|
| `886a241309014000946c8f37cc9db2ab` | `small_temporal-B-fresh` | `FileNotFoundError` | `0` | Caught missing `(root / exp).mkdir()` during initial execution (subsequently fixed) |
| `09a42a66be6d4e17af97b8798d2eb351` | `small_temporal-INVALID_EXP-fresh` | `ValueError` | `0` | Intentional invalid-experiment test (`--experiment INVALID_EXP`) |

## Memory usage

| Run | Mode | Pipeline (s) | Bundle & parity (s) | Total elapsed (s) | Peak RSS (MB) | Max swap increase (MB) |
|---|---|---:|---:|---:|---:|---:|
| Small B Extended | `imported_existing` | `11.700` *(Stage 10.2)* | — | — | `531.055` *(Stage 10.2)* | — |
| Small B Extended | `fresh_train` | `5.553` | `3.410` | `8.966` | `657.293` | `0.0` |
| Medium E Extended | `imported_existing` | `73.040` *(Stage 10.2)* | — | — | `1,135.493` *(Stage 10.2)* | — |
| Medium E Extended | `fresh_train` | `31.379` | `14.798` | `46.179` | `1,202.700` | `0.0` |

Fresh runs stayed far below the 10 GB project target with zero swap growth. Decimal MB uses `1 MB = 1,000,000 B`.

## MLflow UI verification

Launched `mlflow ui` temporarily against `sqlite:///mlflow/mlflow.db` on `127.0.0.1:5055` (startup `3.57 s`) and verified:

- `GET /` returned HTTP `200`
- `POST /api/2.0/mlflow/experiments/search` returned `hm-recsys-hybrid` and `Default`
- `POST /api/2.0/mlflow/runs/search` returned `6` runs (`4 FINISHED`, `2 FAILED`)
- `GET /api/2.0/mlflow/artifacts/list` for `medium_temporal-E-fresh` returned `['bundle', 'evaluation', 'metadata', 'models']`

## Test results

| Verification | Command | Result |
|---|---|---|
| Unit tests (with `mlops`) | `uv run --group api --group mlops pytest -m "not integration" -v` | `57 passed, 6 deselected, 2 warnings` (`2.63 s`) |
| Integration suite (with `mlops`) | `uv run --group api --group mlops pytest -m integration -v` | `5 passed, 1 skipped, 57 deselected, 1 warning` (`34.53 s`) — `test_docker_api_parity` skipped when `DOCKER_API_URL` is unset |
| Lint | `uv run --group api --group mlops ruff check .` | Passed |
| Type checking | `uv run --group api --group mlops mypy src` | Passed (`41` source files) |
| Lazy import isolation | `import hm_recsys.api.main, hm_recsys.tracking; assert "mlflow" not in sys.modules` | Passed (`NO_MLFLOW_IMPORT_LEAK_OK`) |
| Artifact safety check | Audited all 6 SQLite runs via `MlflowClient` | Zero forbidden or `.parquet` artifacts |

14 of the 15 new tests in `tests/unit/test_mlflow_tracking.py` run with zero MLflow dependency (preserving CI compatibility under `--group api`); the real SQLite roundtrip test uses `pytest.importorskip("mlflow")`. The two pre-existing dependency deprecation warnings (`StarletteDeprecationWarning` and `LGBMDeprecationWarning`) remain unchanged.

## Reproduction commands

```bash
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4

# Install optional MLOps tools alongside API tools (keeps API Docker image unchanged)
uv sync --locked --group api --group mlops

# Import existing verified Stage 11 runs
uv run --group api --group mlops hm-recsys log-existing-run --config configs/data_small_temporal.yaml
uv run --group api --group mlops hm-recsys log-existing-run --config configs/data_medium_temporal.yaml

# Run fresh tracked training and build new candidate bundles (does not overwrite serving pins)
uv run --group api --group mlops hm-recsys train-tracked --config configs/data_small_temporal.yaml
uv run --group api --group mlops hm-recsys train-tracked --config configs/data_medium_temporal.yaml

# Inspect runs, params, metrics, and artifacts in the local UI
uv run --group api --group mlops mlflow ui \
  --backend-store-uri sqlite:///mlflow/mlflow.db \
  --default-artifact-root ./mlflow/artifacts \
  --host 127.0.0.1 --port 5050
```

## Limitations

- Tracking uses a local SQLite backend and filesystem artifact store intended for single-machine experimentation, not multi-user remote serving.
- `run_selected_hybrid()` intentionally skips A–E ablation comparisons when running a single selected configuration, so `gained_vs_A` and `lost_vs_A` default to zero on standalone runs.
- Fresh training and model promotion remain strictly manual; automated deployment, MLflow Model Registry promotion workflows, Prefect orchestration, and Prometheus monitoring are deferred to later stages.
- Remote GitHub Actions CI was not re-run because no commit, push, or PR was performed.
