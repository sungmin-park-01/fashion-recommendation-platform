"""Prometheus metrics for the FastAPI recommendation service.

Uses an isolated ``CollectorRegistry`` per application instance so tests never
collide on global collectors, while still registering the standard process, GC,
and platform collectors (exposing ``process_resident_memory_bytes`` and
``process_cpu_seconds_total`` on Linux without duplicating them).
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)

# High-resolution buckets focused on the 1-10 ms typical inference latency range.
LATENCY_BUCKETS: tuple[float, ...] = (
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
)

ALLOWED_ROUTES: frozenset[str] = frozenset(
    {
        "/health",
        "/ready",
        "/model-info",
        "/recommendations/{user_id}",
        "/similar-items/{item_id}",
        "/metrics",
    }
)

ALLOWED_METHODS: frozenset[str] = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)

ALLOWED_STRATEGIES: frozenset[str] = frozenset({"hybrid", "popularity"})

ERROR_TYPES: dict[int, str] = {
    422: "validation_error",
    500: "internal_error",
    503: "not_ready",
}


class APIMetrics:
    """Bounded-cardinality Prometheus metrics registry for one API worker."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        ProcessCollector(registry=self.registry)
        GCCollector(registry=self.registry)
        PlatformCollector(registry=self.registry)

        self.http_requests_total = Counter(
            "http_requests_total",
            "Total HTTP requests handled by the API.",
            labelnames=("method", "endpoint", "status_code"),
            registry=self.registry,
        )
        self.recommendation_requests_total = Counter(
            "recommendation_requests_total",
            "Total successful recommendation requests by strategy.",
            labelnames=("strategy",),
            registry=self.registry,
        )
        self.recommendation_fallback_total = Counter(
            "recommendation_fallback_total",
            "Total recommendation responses that used fallback items.",
            labelnames=("strategy",),
            registry=self.registry,
        )
        self.recommendation_errors_total = Counter(
            "recommendation_errors_total",
            "Total failed recommendation requests by bounded error type.",
            labelnames=("error_type",),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "End-to-end HTTP request duration in seconds.",
            labelnames=("method", "endpoint"),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.recommendation_duration_seconds = Histogram(
            "recommendation_duration_seconds",
            "Recommendation engine inference duration in seconds (including prediction lock).",
            labelnames=("strategy",),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "model_loaded",
            "Whether a validated recommendation bundle is currently loaded (1=yes, 0=no).",
            registry=self.registry,
        )
        self.model_load_duration_seconds = Gauge(
            "model_load_duration_seconds",
            "Time spent validating and loading the active model bundle in seconds.",
            registry=self.registry,
        )
        self.http_requests_in_progress = Gauge(
            "http_requests_in_progress",
            "Number of HTTP requests currently being processed.",
            labelnames=("method", "endpoint"),
            registry=self.registry,
        )
        self.model_loaded.set(0.0)
        self.model_load_duration_seconds.set(0.0)

    @staticmethod
    def normalize_route(route_template: str | None) -> str:
        if route_template in ALLOWED_ROUTES:
            return route_template
        return "unmatched"

    @staticmethod
    def normalize_method(method: str) -> str:
        upper = method.upper()
        if upper in ALLOWED_METHODS:
            return upper
        return "OTHER"

    @staticmethod
    def normalize_strategy(strategy: str) -> str:
        if strategy in ALLOWED_STRATEGIES:
            return strategy
        return "unknown"

    @staticmethod
    def classify_error(status_code: int) -> str:
        return ERROR_TYPES.get(status_code, "other_error")

    def set_model_loaded(self, duration_seconds: float) -> None:
        self.model_load_duration_seconds.set(max(0.0, duration_seconds))
        self.model_loaded.set(1.0)

    def set_model_unloaded(self) -> None:
        self.model_loaded.set(0.0)

    def record_http(
        self, method: str, endpoint: str, status_code: int, duration_seconds: float
    ) -> None:
        norm_method = self.normalize_method(method)
        norm_endpoint = self.normalize_route(endpoint)
        self.http_requests_total.labels(
            method=norm_method,
            endpoint=norm_endpoint,
            status_code=str(status_code),
        ).inc()
        self.http_request_duration_seconds.labels(
            method=norm_method,
            endpoint=norm_endpoint,
        ).observe(max(0.0, duration_seconds))

    def record_recommendation(
        self, strategy: str, fallback_used: bool, duration_seconds: float
    ) -> None:
        norm_strategy = self.normalize_strategy(strategy)
        self.recommendation_requests_total.labels(strategy=norm_strategy).inc()
        if fallback_used:
            self.recommendation_fallback_total.labels(strategy=norm_strategy).inc()
        self.recommendation_duration_seconds.labels(strategy=norm_strategy).observe(
            max(0.0, duration_seconds)
        )

    def record_recommendation_error(self, status_code: int) -> None:
        error_type = self.classify_error(status_code)
        self.recommendation_errors_total.labels(error_type=error_type).inc()

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
