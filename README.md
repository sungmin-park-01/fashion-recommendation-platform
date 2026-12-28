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
curl -LsSf https://astral.sh/uv/install.sh | sh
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
uv run pytest -m "not integration"
uv run ruff check .
uv run mypy src
```

## Recommendation API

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

Create the lock file locally before the first Docker build:

```bash
uv lock
cp .env.example .env
docker compose config
docker compose up --build api postgres
```

Open `http://localhost:8000/health` after both containers are healthy.

## Memory rules

- Normal target: 8–10 GB for the project
- Warning: 10–12 GB
- Reduce workload: 12–14 GB
- Abort the experiment: above 14 GB or sustained red memory pressure
- Run the API with one worker because every worker can load another model copy
