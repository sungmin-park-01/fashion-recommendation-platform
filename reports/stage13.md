# Stage 13. Docker containerization and CI testing

Stage 13 packages the verified Stage 12 FastAPI recommendation service into a reproducible multi-stage Docker image, composes it with PostgreSQL under explicit memory limits, validates full-audience parity for both Small and Medium Stage 11 bundles, benchmarks the containerized Medium service against the Stage 12 local baseline, and extends GitHub Actions CI with linting, strict typing, image build, Compose validation, and synthetic container smoke testing. No model artifacts, retrieval logic, ranking features, or recommendation algorithms were modified.

## Docker architecture

The API image uses a two-stage build based on `python:3.11-slim`:

- **Builder stage**: Copies `uv` from `ghcr.io/astral-sh/uv:0.11.30`, installs locked runtime and API dependencies from `pyproject.toml` and `uv.lock` (`uv sync --locked --no-dev --group api`), and keeps the editable source layout so `hm_recsys.config.PROJECT_ROOT` resolves to `/app`.
- **Runtime stage**: Installs only `libgomp1` for LightGBM/OpenMP runtime support, creates a non-root system user (`appuser`, `uid=10001`, `gid=10001`), and copies only `.venv`, `src`, and `configs`. `uv`, compilers, and `curl` are absent from the runtime image.
- **Process and healthcheck**: Runs a single Uvicorn worker as PID 1 (`0.0.0.0:8000`, `--workers 1`, `--no-access-log`, `--timeout-graceful-shutdown 15`) with no reload. Docker `HEALTHCHECK` probes `http://127.0.0.1:8000/ready` using Python's standard library.

`.dockerignore` excludes `.ai`, `.git`, `.github`, `.venv`, caches, `.env*`, `data`, `artifacts`, `reports`, `notebooks`, `mlruns`, `.prefect`, `postgres_data`, `tests`, `scripts`, `STATUS.md`, `Makefile`, and `docker-compose.yml`. The transferred build context was `554.86 kB`.

## Container configuration

`docker-compose.yml` defines two services on an isolated bridge network (`recsys`):

| Service | Image | Memory limit | Exposure | Healthcheck | Storage |
|---|---|---:|---|---|---|
| `api` | `hm-recsys-api:local` | `2 GiB` (`2,147,483,648` B) | `127.0.0.1:${API_PORT:-8000}:8000` | Python HTTP probe on `/ready` (15 s interval) | Read-only bind mount to `/app/model_bundle` |
| `postgres` | `postgres:17-alpine` | `1 GiB` (`1,073,741,824` B) | Internal `5432/tcp` only (`expose`, no host port) | `pg_isready -U $POSTGRES_USER -d $POSTGRES_DB` (10 s interval) | Named volume `postgres_data` |

The Compose file requires `POSTGRES_PASSWORD` from `.env` with no hardcoded password. `.env.example` provides non-secret local placeholders, and `.env` remains Git-ignored. Recommendation requests do not connect to PostgreSQL.

### Local vs CI platform

| Environment | Platform | Execution status |
|---|---|---|
| Local (Apple Silicon, Docker Desktop 29.4.3) | `linux/arm64` (`aarch64`, 10 vCPUs, `8.32 GB` VM `MemTotal`) | Built and executed end-to-end |
| GitHub Actions (`ubuntu-latest`) | `linux/amd64` (hosted runner) | Workflow updated; remote run not executed (no push/PR) |

`implicit==0.7.3`, `lightgbm==4.7.0`, and Python `3.11.18` all installed from `uv.lock` and executed cleanly on `linux/arm64` inside the container.

## Image size

| Metric | Value | Notes |
|---|---|---|
| Build duration | `30.7 s` | Clean multi-stage build on local Apple Silicon |
| Build context | `554.86 kB` | Verified via BuildKit output |
| `docker image inspect` `.Size` | `273,898,077` B (`273.90 MB`) | Compressed image manifest/layer size |
| `docker images` disk size | `1.25 GB` | Local containerd image store reported size |
| Runtime user | `uid=10001(appuser)` | Non-root verified via `docker run --entrypoint id` |
| `/app` entries | `.venv`, `configs`, `src` | No `.git`, `data`, `artifacts`, or `.env` |

## Model bundle mounting

Stage 11 bundles are mounted read-only into `/app/model_bundle` and resolved via `MODEL_BUNDLE_DIR=/app/model_bundle`:

- Default (`HOST_MODEL_BUNDLE_DIR`): `./artifacts/model_bundle/medium_temporal/v1-6e16972a5cd84411bcacf45051ca2749`
- Small override: `./artifacts/model_bundle/small_temporal/v1-e1078231d8fb45d2bd0c414f32c37e1c`

Attempting to write inside the mounted directory from inside the container failed as expected with `Read-only file system`.

## PostgreSQL validation

| Check | Result |
|---|---|
| Startup and healthcheck | `healthy` (both `api` and `postgres` reached healthy in `10.060 s`) |
| `pg_isready` | `/var/run/postgresql:5432 - accepting connections` |
| Server version & SQL | `PostgreSQL 17.10 on aarch64-unknown-linux-musl`; `SELECT 1` returned `1` |
| Compose-network connectivity (`api` → `postgres:5432`) | Verified with one-off `psycopg.connect(...)`: `('recsys', 1)` |
| Restart persistence | Inserted marker row into temporary table, restarted `postgres` (healthy in `10.020 s`), verified `1|stage13-persisted`, dropped table |

No database schema, migrations, or event endpoints were added in this stage.

## Memory limits and actual usage

Docker Desktop settings were reported by `docker info`, while actual usage was measured separately via `/proc/1/status` inside the API container, `docker stats --no-stream`, and host `psutil.swap_memory()`.

| Metric | Value | Limit / target |
|---|---|---|
| Docker VM configured `MemTotal` (reported by `docker info`) | `8,321,712,128` B (`8.32 GB` / `7.75 GiB`, 10 vCPUs) | Recommended start: `6 GB` |
| API container limit (`docker inspect`) | `2,147,483,648` B (`2 GiB`) | `2 GB` |
| PostgreSQL container limit (`docker inspect`) | `1,073,741,824` B (`1 GiB`) | `1 GB` |
| API process `VmRSS` at ready | `338.39 MB` (`VmHWM`: `345.42 MB`) | — |
| API process peak `VmRSS` / `VmHWM` during load | `508.52 MB` | — |
| API container `docker stats` at ready | `243.79 MB` (`232.5 MiB`, `11.35%`) | `2 GiB` |
| API container `docker stats` peak during load | `426.67 MB` (`406.9 MiB`, `19.87%`) | `2 GiB` |
| PostgreSQL container `docker stats` (steady) | `20.85 MB` (`19.88 MiB`, `1.94%`) | `1 GiB` |
| Combined container memory peak (API + PostgreSQL) | `447.51 MB` | Target `≤ 4 GB`, max `≤ 12 GB` |
| Host system swap change | `0` B (`before=0`, `after=0`, `max_growth=0`) | — |
| `OOMKilled` / `RestartCount` (both containers) | `false` / `0` | — |

On cgroup v2, `/proc/1/status` `VmRSS` is higher than `docker stats` `MemUsage` because `docker stats` excludes inactive reclaimable file-backed page cache while `VmRSS` counts all resident pages mapped into the Python process address space. All decimal MB values use `1 MB = 1,000,000 B`.

## Local vs Docker benchmark results

`scripts/benchmark_api.py` was extended with `--base-url` and `--container` flags so the exact Stage 12 workload (seed 42, 20 warmups, 90% distinct ALS users / 10% synthetic new users, 10 s client timeout, keep-alive pool of 20, concurrent parity check of 20 requests, and access-log redaction check) ran against the live Medium container. Aggregate metrics are saved in [stage13_medium.json](resource_usage/stage13_medium.json).

### Startup and first request (Medium)

| Metric | Stage 12 Local | Stage 13 Docker | Delta |
|---|---:|---:|---:|
| Startup to `/ready` (s) | `0.655` | `0.729` | `+0.074` |
| Model load (ms) | `51.243` | `87.341` | `+36.098` |
| First request RTT (ms) | `9.452` | `18.211` | `+8.759` |

### Workload comparison (Medium)

| Scenario (n, concurrency) | Local Mean / P50 / P95 / P99 (ms) | Local Req/s | Docker Mean / P50 / P95 / P99 (ms) | Docker Req/s | Docker Errors / Timeouts |
|---|---|---:|---|---:|---|
| 100, c=1 | `2.888 / 2.853 / 3.584 / 4.140` | `345.422` | `4.547 / 4.095 / 7.272 / 11.799` | `218.995` | `0 / 0` |
| 1,000, c=1 | `2.787 / 2.725 / 3.501 / 4.352` | `358.090` | `4.329 / 4.044 / 5.724 / 8.451` | `230.052` | `0 / 0` |
| 200, c=5 | `12.170 / 12.080 / 14.085 / 15.205` | `406.605` | `18.146 / 17.562 / 21.429 / 35.516` | `272.410` | `0 / 0` |
| 200, c=10 | `23.669 / 23.974 / 25.658 / 26.442` | `412.936` | `37.990 / 35.901 / 46.489 / 68.135` | `256.639` | `0 / 0` |
| 200, c=20 (run 1) | `46.185 / 47.957 / 50.278 / 50.671` | `411.455` | `71.900 / 70.743 / 91.598 / 110.948` | `265.323` | `0 / 0` |
| 200, c=20 (run 2) | `46.538 / 48.137 / 51.257 / 52.340` | `409.670` | `70.868 / 71.179 / 83.543 / 85.855` | `269.367` | `0 / 0` |

Docker completed all `1,900 / 1,900` timed requests with zero errors and zero timeouts, passed the 20-request concurrent payload parity check, and confirmed no customer IDs appeared in container logs. Sequential mean latency increased by `+1.542 ms` (`~1.55×`), consistent with Docker Desktop macOS VM networking, virtiofs read-only mount overhead during startup, and Linux container scheduling. The single-worker prediction lock remains the throughput ceiling at higher concurrency.

Example responses matched Stage 12 exactly:
- `/recommendations/stage12-example?k=1`: `strategy="popularity"`, `fallback_used=true`, `article_id="0751471001"`, `ranking_score=0.041643836820103586`, `sources=["recent_popularity", "global_popularity"]`
- `/similar-items/0108775015?k=1`: `article_id="0108775044"`, `similarity=0.36159130930900574`

## CI workflow

[.github/workflows/ci.yml](../.github/workflows/ci.yml) keeps the `push` (`main`) and `pull_request` triggers with `contents: read` permission and defines two jobs on `ubuntu-latest` (`linux/amd64`):

1. **`test`**: Installs Python 3.11 and locked dependencies (`uv sync --locked --group api`), then runs `ruff check .`, `mypy src`, and `pytest -m "not integration" -v`.
2. **`docker`** (`needs: test`): Builds `hm-recsys-api:ci`, validates `docker compose config -q` with a non-secret CI placeholder password, and runs `scripts/smoke_docker.py --image hm-recsys-api:ci`.

`scripts/smoke_docker.py` requires no local H&M data or Medium model bundle. It constructs a tiny reproducible synthetic v1 bundle matching `tests/unit/conftest.py`, mounts it read-only, verifies non-root execution, native library imports, `/health`, `/ready`, `/model-info`, hybrid recommendation deduplication and seen-item exclusion, cold-user fallback, similar-item lookup, 404/422 handling, graceful `SIGTERM` exit (`0`), log redaction, and non-zero startup failure on a corrupted bundle.

**Remote CI status**: Because no commit, push, or pull request was created in this task, the GitHub Actions workflow has **not** been executed on GitHub's `linux/amd64` runners yet.

## Test results

| Verification | Command / scope | Result |
|---|---|---|
| Unit tests (non-integration) | `uv run --group api pytest -m "not integration" -v` | `42 passed, 6 deselected, 2 warnings` (`1.02 s`) |
| Local integration suite | `uv run --group api pytest -m integration -v` | `5 passed, 1 skipped, 42 deselected, 1 warning` (`27.71 s`) — `test_docker_api_parity` skipped when `DOCKER_API_URL` is unset |
| Medium Docker parity | `DOCKER_API_URL=http://127.0.0.1:8000 DOCKER_API_SCALE=medium ... -k test_docker_api_parity` | `1 passed` (`20.26 s`, `2,119/2,119` users + new user + concurrent + similar items) |
| Small Docker parity | `DOCKER_API_URL=http://127.0.0.1:8000 DOCKER_API_SCALE=small ... -k test_docker_api_parity` | `1 passed` (`5.67 s`, `525/525` users + new user + concurrent + similar items) |
| Synthetic Docker smoke test | `uv run --group api python scripts/smoke_docker.py --image hm-recsys-api:local` | Passed (`uid=10001`, graceful exit `0`, corrupt bundle exit `3`) |
| API restart recovery | `docker compose restart api` | Ready in `0.645 s`, post-restart HTTP 200 |
| Lint | `uv run --group api ruff check .` | Passed |
| Type checking | `uv run --group api mypy src` | Passed (`39` source files) |
| Compose validation | `docker compose config -q` | Passed (exit `0`) |

The two existing dependency deprecation warnings (`StarletteDeprecationWarning` for `TestClient` with `httpx`, and `LGBMDeprecationWarning` for `eval_set`) remain unchanged.

## Problems and solutions

1. **`docker image inspect` `.VirtualSize` error**: Docker Engine v29 removed the `.VirtualSize` template field. Switched to `.Size` and recorded both `docker image inspect` (`273.90 MB`) and `docker images` (`1.25 GB`).
2. **Editable layout inside multi-stage Docker build**: `src/hm_recsys/config.py` derives `PROJECT_ROOT` from `Path(__file__).resolve().parents[2]`. Kept the editable install and copied `/app/src` and `/app/configs` into the runtime stage so `PROJECT_ROOT` stays `/app`.
3. **Line-length lint findings in new scripts**: Initial `ruff check .` reported 4 `E501` errors in `scripts/benchmark_api.py` and `scripts/smoke_docker.py`. Wrapped those lines and re-verified `ruff` and `mypy`.
4. **PostgreSQL host port exposure**: Original Compose bound `5432:5432` to the host and used a default password fallback. Switched to internal-only `expose: ["5432"]` and required `POSTGRES_PASSWORD` via `.env`.

## Remaining limitations

- GitHub Actions CI has not yet been executed remotely on `linux/amd64`; only local `linux/arm64` execution was verified.
- The Docker Desktop VM was configured with `8.32 GB` (`7.75 GiB`), slightly above the `6 GB` starting recommendation, while actual combined container usage stayed below `0.45 GB`.
- High-concurrency latency reflects single-worker `prediction_lock` serialization; long-duration fixed-concurrency soak testing remains open.
- `uv.lock` contains revision 3 (compatible with both local `uv 0.12.1` and Docker/CI `uv 0.11.30` in this run).

## Next steps

- Commit and push on a feature branch (with user approval) and open a PR to verify the `test` and `docker` jobs on GitHub Actions `linux/amd64`.
- Proceed to the next stage (e.g., event ingestion schema/API backed by PostgreSQL, Prometheus metrics, or MLflow/Prefect pipeline integration) while keeping the existing single-worker `ModelBundle` serving contract.
