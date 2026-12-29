import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hm_recsys.api.main import create_app
from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.serving import ModelBundle, Recommender


def _load_audience(scale: str) -> tuple[Any, list[str]]:
    dataset = f"{scale}_temporal"
    cfg = load_config(f"configs/data_{dataset}.yaml")
    run_id = cfg["serving"]["source_run_id"]
    root = PROJECT_ROOT / "artifacts"
    bundle = root / "model_bundle" / dataset / f"v1-{run_id}"
    reference = root / dataset / "hybrid" / run_id / "extended/per_user.parquet"
    mapping = PROJECT_ROOT / "data/silver" / dataset / "evaluation_users.parquet"
    if not all(p.exists() for p in [bundle, reference, mapping]):
        pytest.skip("The pinned validation audience and Stage 11 bundle are required.")
    users = (
        pl.read_parquet(reference, columns=["user_idx"])
        .unique()
        .join(pl.read_parquet(mapping), on="user_idx", validate="1:1")
        .sort("user_idx")["customer_id"]
        .to_list()
    )
    return bundle, users


def _verify_audience_parity(
    client: TestClient | httpx.Client,
    engine: Recommender,
    users: list[str],
) -> None:
    def compare(user: str) -> None:
        expected = engine.recommend(user)
        response = client.get("/recommendations/" + user)
        assert response.status_code == 200
        data = response.json()
        assert (
            data["user_id"] == user
            and data["model_version"] == engine.bundle.manifest["model_version"]
        )
        assert data["returned_count"] == len(expected)
        cold = user not in engine.bundle.als.user_indices
        assert data["fallback_used"] == (cold or any(r["is_fallback"] for r in expected))
        assert data["strategy"] == ("popularity" if cold else "hybrid")
        assert data["recommendations"] == [
            dict(
                article_id=f"{r['article_id']:010d}",
                rank=r["rank"],
                ranking_score=r["ranking_score"],
                sources=r["sources"],
                is_fallback=r["is_fallback"],
            )
            for r in expected
        ]

    for user in [*users, "stage12-new"]:
        compare(user)
    # Compare concurrent responses against sequential request results.
    batch = [*users[:8], "stage12-new"] * 2

    def payload(user: str) -> dict[str, Any]:
        data: dict[str, Any] = client.get("/recommendations/" + user).json()
        data.pop("latency_ms")
        return data

    oracle = {u: payload(u) for u in set(batch)}
    with ThreadPoolExecutor(max_workers=5) as executor:
        assert list(executor.map(payload, batch)) == [oracle[u] for u in batch]
    article = engine.bundle.catalog["article_id"][0]
    similar = client.get(f"/similar-items/{article}?k=50").json()
    assert [
        (int(r["article_id"]), r["similarity"]) for r in similar["similar_items"]
    ] == engine.bundle.neighbors.similar_items(article, 50)


@pytest.mark.integration
@pytest.mark.parametrize(("scale", "count"), [("small", 525), ("medium", 2119)])
def test_validation_audience_api_parity(scale: str, count: int) -> None:
    bundle, users = _load_audience(scale)
    assert len(users) == count
    engine = Recommender(ModelBundle.load(bundle))
    with TestClient(create_app(bundle)) as client:
        _verify_audience_parity(client, engine, users)


@pytest.mark.integration
def test_docker_api_parity() -> None:
    url = os.environ.get("DOCKER_API_URL")
    scale = os.environ.get("DOCKER_API_SCALE")
    if not url or not scale:
        pytest.skip("Set DOCKER_API_URL and DOCKER_API_SCALE to verify a live container.")
    expected_counts = {"small": 525, "medium": 2119}
    if scale not in expected_counts:
        raise ValueError(f"Unsupported DOCKER_API_SCALE: {scale}")
    bundle, users = _load_audience(scale)
    assert len(users) == expected_counts[scale]
    engine = Recommender(ModelBundle.load(bundle))
    with httpx.Client(
        base_url=url,
        timeout=10,
        trust_env=False,
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=10),
    ) as client:
        assert client.get("/health").json()["status"] == "ok"
        ready = client.get("/ready").json()
        info = client.get("/model-info").json()
        version = engine.bundle.manifest["model_version"]
        assert ready["status"] == "ready" and ready["model_loaded"] is True
        assert ready["model_version"] == version
        assert info["model_version"] == version
        _verify_audience_parity(client, engine, users)
