from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")

from fastapi.testclient import TestClient  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402

from hm_recsys.api.main import create_app  # noqa: E402
from hm_recsys.serving import Recommender  # noqa: E402


def _parse_samples(payload: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    samples: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            labels = tuple(sorted(sample.labels.items()))
            samples[(sample.name, labels)] = float(sample.value)
    return samples


def _sample(
    samples: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    name: str,
    **labels: str,
) -> float:
    return samples.get((name, tuple(sorted(labels.items()))), 0.0)


def test_metrics_lifecycle_strategies_and_privacy(exported: Path) -> None:
    app = create_app(exported)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/recommendations/0").status_code == 200
        assert client.get("/recommendations/secret-user-999?k=1").status_code == 200
        assert client.get("/similar-items/0000000100?k=5").status_code == 200
        assert client.get("/unknown/secret-id-12345").status_code == 404
        assert client.get("/recommendations/secret-user-999?k=0").status_code == 422

        with patch.object(Recommender, "recommend", side_effect=RuntimeError("private-secret-msg")):
            assert client.get("/recommendations/0").status_code == 500

        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "text/plain" in resp.headers["content-type"]
        body = resp.text
        samples = _parse_samples(body)

        # Model lifecycle gauges
        assert _sample(samples, "model_loaded") == 1.0
        assert _sample(samples, "model_load_duration_seconds") > 0.0

        # HTTP counters separate health/ready/metrics/unmatched from recommendations
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="/health",
                method="GET",
                status_code="200",
            )
            == 1.0
        )
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="/ready",
                method="GET",
                status_code="200",
            )
            == 1.0
        )
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="/recommendations/{user_id}",
                method="GET",
                status_code="200",
            )
            == 2.0
        )
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="/recommendations/{user_id}",
                method="GET",
                status_code="422",
            )
            == 1.0
        )
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="/recommendations/{user_id}",
                method="GET",
                status_code="500",
            )
            == 1.0
        )
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="unmatched",
                method="GET",
                status_code="404",
            )
            == 1.0
        )

        # Recommendation strategy, fallback, and error counters
        assert _sample(samples, "recommendation_requests_total", strategy="hybrid") == 1.0
        assert _sample(samples, "recommendation_requests_total", strategy="popularity") == 1.0
        assert _sample(samples, "recommendation_fallback_total", strategy="hybrid") == 0.0
        assert _sample(samples, "recommendation_fallback_total", strategy="popularity") == 1.0
        assert _sample(samples, "recommendation_errors_total", error_type="validation_error") == 1.0
        assert _sample(samples, "recommendation_errors_total", error_type="internal_error") == 1.0

        # Histograms recorded for both HTTP and recommendation engine
        assert (
            _sample(
                samples,
                "http_request_duration_seconds_count",
                endpoint="/recommendations/{user_id}",
                method="GET",
            )
            == 4.0
        )
        assert (
            _sample(samples, "recommendation_duration_seconds_count", strategy="hybrid") == 1.0
        )
        assert (
            _sample(samples, "recommendation_duration_seconds_count", strategy="popularity") == 1.0
        )

        # In-flight gauges: only the active /metrics scrape itself may be 1.0
        for (name, labels), value in samples.items():
            if name == "http_requests_in_progress":
                expected = 1.0 if dict(labels).get("endpoint") == "/metrics" else 0.0
                assert value == expected

        # Bounded labels and privacy protection
        for forbidden in (
            "secret-user-999",
            "0000000100",
            "secret-id-12345",
            "private-secret-msg",
        ):
            assert forbidden not in body

        allowed_endpoints = {
            "/health",
            "/ready",
            "/model-info",
            "/recommendations/{user_id}",
            "/similar-items/{item_id}",
            "/metrics",
            "unmatched",
        }
        for (name, labels) in samples:
            if name.startswith(("http_", "recommendation_")):
                label_dict = dict(labels)
                assert set(label_dict) <= {
                    "method",
                    "endpoint",
                    "status_code",
                    "strategy",
                    "error_type",
                    "le",
                }
                if "endpoint" in label_dict:
                    assert label_dict["endpoint"] in allowed_endpoints

    # After shutdown, model_loaded drops back to 0 and /recommendations returns 503.
    with TestClient(app) as after_client:
        assert after_client.get("/metrics").status_code == 200
    no_lifespan = TestClient(app)
    assert no_lifespan.get("/recommendations/0").status_code == 503
    post_samples = _parse_samples(no_lifespan.get("/metrics").text)
    assert _sample(post_samples, "model_loaded") == 0.0
    assert _sample(post_samples, "recommendation_errors_total", error_type="not_ready") == 1.0


def test_metrics_concurrent_consistency(exported: Path) -> None:
    app = create_app(exported)
    with TestClient(app) as client:
        batch = ["0", "new-user-concurrent"] * 10

        def call(user: str) -> int:
            return client.get(f"/recommendations/{user}?k=2").status_code

        with ThreadPoolExecutor(max_workers=5) as executor:
            statuses = list(executor.map(call, batch))
        assert all(code == 200 for code in statuses)

        samples = _parse_samples(client.get("/metrics").text)
        assert _sample(samples, "recommendation_requests_total", strategy="hybrid") == 10.0
        assert _sample(samples, "recommendation_requests_total", strategy="popularity") == 10.0
        assert _sample(samples, "recommendation_fallback_total", strategy="popularity") == 10.0
        assert (
            _sample(
                samples,
                "http_requests_total",
                endpoint="/recommendations/{user_id}",
                method="GET",
                status_code="200",
            )
            == 20.0
        )
        assert (
            _sample(
                samples,
                "http_requests_in_progress",
                endpoint="/recommendations/{user_id}",
                method="GET",
            )
            == 0.0
        )
