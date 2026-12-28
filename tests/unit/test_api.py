from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hm_recsys.api.main import create_app
from hm_recsys.serving import ModelBundle, Recommender


def test_api_contract_and_lifecycle(exported: Path) -> None:
    app = create_app(exported)
    with (
        patch.object(ModelBundle, "load", wraps=ModelBundle.load) as load,
        TestClient(app) as client,
    ):
        assert client.get("/health").json()["status"] == "ok"
        ready = client.get("/ready").json()
        info = client.get("/model-info").json()
        assert ready["model_loaded"] and info["model_version"] == ready["model_version"]
        assert info["feature_count"] == 20 and info["model_cutoff"] == "2020-08-26"
        known = client.get("/recommendations/0").json()
        assert known["strategy"] == "hybrid" and not known["fallback_used"]
        ids = [int(r["article_id"]) for r in known["recommendations"]]
        assert len(set(ids)) == known["returned_count"] == len(ids) < 10
        assert all((a - 100) % 3 != 0 for a in ids)
        new = client.get("/recommendations/new?k=1")
        item = new.json()["recommendations"][0]
        assert new.json()["strategy"] == "popularity" and new.json()["fallback_used"]
        assert item["rank"] == 1 and len(item["article_id"]) == 10 and new.headers["X-Request-ID"]
        similar = client.get("/similar-items/0000000100?k=50").json()
        neighbors = [r["article_id"] for r in similar["similar_items"]]
        assert neighbors and len(set(neighbors)) == len(neighbors) and "0000000100" not in neighbors
        assert client.get("/similar-items/9999999999").status_code == 404
        with patch.object(
            app.state.service.engine.bundle.neighbors, "similar_items", return_value=[]
        ):
            assert client.get("/similar-items/100").json()["returned_count"] == 0
        for url in [
            "/recommendations/%20",
            "/recommendations/x?k=0",
            "/recommendations/x?k=11",
            "/recommendations/x?k=no",
            "/recommendations/" + "x" * 129,
            "/similar-items/%20",
            "/similar-items/12345678901",
            "/similar-items/a",
            "/similar-items/100?k=51",
        ]:
            assert client.get(url).status_code == 422
        with patch.object(Recommender, "recommend", side_effect=RuntimeError("private path")):
            response = client.get("/recommendations/0")
            assert response.status_code == 500 and "private" not in response.text
        assert load.call_count == 1
    assert app.state.service is None
    assert TestClient(app).get("/ready").status_code == 503


def test_corrupt_bundle_fails_startup(exported: Path) -> None:
    (exported / "ranker/model.txt").write_text("damaged")
    with pytest.raises(ValueError, match="checksum"), TestClient(create_app(exported)):
        pytest.fail("Startup accepted damaged bundle")
