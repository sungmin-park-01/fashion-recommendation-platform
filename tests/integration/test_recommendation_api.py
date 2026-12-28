from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hm_recsys.api.main import create_app
from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.serving import ModelBundle, Recommender


@pytest.mark.integration
@pytest.mark.parametrize(("scale", "count"), [("small", 525), ("medium", 2119)])
def test_validation_audience_api_parity(scale: str, count: int) -> None:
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
    assert len(users) == count
    engine = Recommender(ModelBundle.load(bundle))
    with TestClient(create_app(bundle)) as client:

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

        def payload(user: str) -> dict:
            data = client.get("/recommendations/" + user).json()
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
