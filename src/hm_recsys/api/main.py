import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi import Path as ApiPath
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.routing import Match

from hm_recsys import __version__
from hm_recsys.api.schemas import (
    ModelInfo,
    Ready,
    Recommendation,
    Recommendations,
    SimilarItem,
    SimilarItems,
)
from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.monitoring.metrics import APIMetrics
from hm_recsys.serving import ModelBundle, Recommender

log = logging.getLogger("uvicorn.error")


def bundle_path() -> Path:
    override = os.environ.get("MODEL_BUNDLE_DIR")
    if override is not None:
        return Path(override)
    cfg = load_config("configs/data_medium_temporal.yaml")
    path: Path = PROJECT_ROOT / cfg["paths"]["artifact_dir"] / "model_bundle"
    return path / str(cfg["sample"]["name"]) / f"v1-{cfg['serving']['source_run_id']}"


@dataclass
class Service:
    engine: Recommender
    loaded_at: datetime
    prediction_lock: Lock = field(default_factory=Lock)


def service(request: Request) -> Service:
    state: Service | None = getattr(request.app.state, "service", None)
    if state is None:
        raise HTTPException(503, "Model is not ready")
    return state


def _match_route_template(app: FastAPI, request: Request, metrics: APIMetrics) -> str:
    for route in app.routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return metrics.normalize_route(getattr(route, "path", None))
    return "unmatched"


def create_app(path: Path | None = None) -> FastAPI:
    metrics = APIMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Uvicorn's default access record contains the unredacted request target.
        access = logging.getLogger("uvicorn.access")
        disabled = access.disabled
        access.disabled = True
        metrics.set_model_unloaded()
        try:
            started = perf_counter()
            try:
                bundle = ModelBundle.load(path if path is not None else bundle_path())
            except Exception:
                log.exception("Model bundle initialization failed")
                raise
            app.state.service = Service(Recommender(bundle), datetime.now(UTC))
            load_seconds = perf_counter() - started
            metrics.set_model_loaded(load_seconds)
            log.info(
                "model_ready version=%s load_ms=%.3f",
                bundle.manifest["model_version"],
                load_seconds * 1000,
            )
            yield
        finally:
            app.state.service = None
            metrics.set_model_unloaded()
            access.disabled = disabled

    app = FastAPI(title="H&M Recommendation API", version=__version__, lifespan=lifespan)
    app.state.metrics = metrics

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = perf_counter()
        request_id = uuid4().hex
        method = metrics.normalize_method(request.method)
        endpoint = _match_route_template(app, request, metrics)
        in_progress = metrics.http_requests_in_progress.labels(method=method, endpoint=endpoint)
        in_progress.inc()
        response: Response | None = None
        try:
            response = await call_next(request)
        except Exception as exc:
            log.error("request_failed request_id=%s exception=%s", request_id, type(exc).__name__)
            response = JSONResponse({"detail": "Internal server error"}, status_code=500)
        finally:
            in_progress.dec()
        duration_seconds = perf_counter() - started
        response.headers["X-Request-ID"] = request_id
        metrics.record_http(method, endpoint, response.status_code, duration_seconds)
        if endpoint == "/recommendations/{user_id}" and response.status_code >= 400:
            metrics.record_recommendation_error(response.status_code)
        state = getattr(app.state, "service", None)
        log.info(
            "method=%s route=%s status=%d duration_ms=%.3f model_version=%s "
            "fallback=%s request_id=%s",
            request.method,
            endpoint,
            response.status_code,
            duration_seconds * 1000,
            state.engine.bundle.manifest["model_version"] if state else "-",
            getattr(request.state, "fallback", "-"),
            request_id,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid request parameters"}, status_code=422)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        body, content_type = metrics.render()
        return Response(content=body, media_type=content_type)

    @app.get("/ready")
    def ready(s: Annotated[Service, Depends(service)]) -> Ready:
        return Ready(
            status="ready",
            model_loaded=True,
            model_version=s.engine.bundle.manifest["model_version"],
        )

    @app.get("/model-info")
    def model_info(s: Annotated[Service, Depends(service)]) -> ModelInfo:
        m = s.engine.bundle.manifest
        return ModelInfo(
            model_version=m["model_version"],
            snapshot_id=m["snapshot_id"],
            model_type=f"Hybrid {m['source_experiment']} Extended",
            retrieval_sources=m["selected_sources"],
            ranking_model=f"LightGBM {m['ranking_settings']['objective']}",
            feature_count=m["feature_count"],
            candidate_k=m["hybrid"]["candidate_k"],
            model_cutoff=m["feature_cutoff"],
            bundle_schema_version=m["bundle_schema_version"],
            model_loaded_at=s.loaded_at,
        )

    @app.get("/recommendations/{user_id}")
    def recommendations(
        request: Request,
        user_id: Annotated[str, ApiPath(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")],
        s: Annotated[Service, Depends(service)],
        k: Annotated[int, Query(ge=1, le=10)] = 10,
    ) -> Recommendations:
        started = perf_counter()
        # A single native Booster is shared by every request in this worker.
        with s.prediction_lock:
            raw = s.engine.recommend(user_id, k)
        cold = user_id not in s.engine.bundle.als.user_indices
        items = [Recommendation(**{**r, "article_id": f"{r['article_id']:010d}"}) for r in raw]
        fallback = cold or any(r.is_fallback for r in items)
        strategy: str = "popularity" if cold else "hybrid"
        engine_seconds = perf_counter() - started
        metrics.record_recommendation(strategy, fallback, engine_seconds)
        request.state.fallback = fallback
        return Recommendations(
            user_id=user_id,
            model_version=s.engine.bundle.manifest["model_version"],
            strategy="popularity" if cold else "hybrid",
            fallback_used=fallback,
            requested_k=k,
            returned_count=len(items),
            recommendations=items,
            latency_ms=engine_seconds * 1000,
        )

    @app.get("/similar-items/{item_id}")
    def similar(
        item_id: Annotated[str, ApiPath(pattern=r"^[0-9]{1,10}$", max_length=10)],
        s: Annotated[Service, Depends(service)],
        k: Annotated[int, Query(ge=1, le=50)] = 10,
    ) -> SimilarItems:
        started = perf_counter()
        bundle = s.engine.bundle
        article = int(item_id)
        if article not in bundle.item_indices:
            raise HTTPException(404, "Unknown article")
        items = [
            SimilarItem(article_id=f"{a:010d}", rank=i, similarity=score)
            for i, (a, score) in enumerate(bundle.neighbors.similar_items(article, k), 1)
        ]
        return SimilarItems(
            item_id=f"{article:010d}",
            model_version=bundle.manifest["model_version"],
            returned_count=len(items),
            similar_items=items,
            latency_ms=(perf_counter() - started) * 1000,
        )

    return app


app = create_app()