import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix, save_npz

from hm_recsys.serving import ModelBundle, Recommender
from hm_recsys.utils.artifacts import train_digest


def test_relocation_and_recommendations(
    exported: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Recommender(ModelBundle.load(exported))
    before = original.recommend("0")
    relocated = tmp_path / "copy"
    shutil.move(exported, relocated)
    api = Recommender(ModelBundle.load(relocated))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected file/model reload")

    monkeypatch.setattr(pl, "read_parquet", forbidden)
    monkeypatch.setattr(ModelBundle, "load", forbidden)
    assert api.recommend("0") == before == api.recommend("0")
    for customer in ("0", "1", "new"):
        result = api.recommend(customer)
        ids = [v["article_id"] for v in result]
        assert len(set(ids)) == len(ids) <= 10
        assert len({(i - 100) // 2 for i in ids}) == len(ids)
        assert all(sum((i - 100) % 3 == c for i in ids) <= 4 for c in range(3))
        if customer == "new":
            assert len(ids) == 10
        else:
            assert len(ids) <= 8
            assert all((i - 100) % 3 != int(customer) for i in ids)
        assert all(v["model_version"] == "synthetic/v1" for v in result)
        assert api.recommend(customer, 2) == result[:2]
    assert all(
        set(v["sources"]) <= {"recent_popularity", "global_popularity"}
        for v in api.recommend("new")
    )
    with pytest.raises(ValueError, match="k must"):
        api.recommend("new", 11)


@pytest.mark.parametrize(
    "damage",
    ["missing", "checksum", "schema_version", "order", "snapshot", "matrix", "mapping", "link"],
)
def test_invalid_bundle(exported: Path, damage: str) -> None:
    path = exported / "manifest.json"
    manifest = json.loads(path.read_text())
    if damage == "missing":
        (exported / "als/als.npz").unlink()
    elif damage == "checksum":
        (exported / "ranker/model.txt").write_text("corrupt")
    elif damage == "schema_version":
        manifest["bundle_schema_version"] = 100
    elif damage == "order":
        manifest["feature_names"].reverse()
    elif damage == "snapshot":
        manifest["snapshot_id"] = "other"
    elif damage == "link":
        (exported / "link").symlink_to(exported / "manifest.json")
    else:
        if damage == "matrix":
            file = "item_to_item/neighbors.npz"
            save_npz(exported / file, csr_matrix((4, 4), dtype=np.float32))
        else:
            file = "features/catalog.parquet"
            pl.read_parquet(exported / file).reverse().write_parquet(exported / file)
        entry = manifest["files"][file]
        manifest["component_bytes"] += (exported / file).stat().st_size - entry["size_bytes"]
        entry.update(
            size_bytes=(exported / file).stat().st_size, sha256=train_digest(exported / file)
        )
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        ModelBundle.load(exported)
