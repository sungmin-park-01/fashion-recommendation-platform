import json
import shutil
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix, save_npz

from hm_recsys.config import load_config
from hm_recsys.models.hybrid import SOURCES
from hm_recsys.pipelines.build_bundle import export_components, seal
from hm_recsys.serving import ModelBundle, Recommender
from hm_recsys.serving.bundle import EXTENDED
from hm_recsys.utils.artifacts import train_digest


@pytest.fixture
def exported(tmp_path: Path) -> Path:
    root = tmp_path / "export"
    config = load_config("configs/base.yaml")
    n = 24
    catalog = pl.DataFrame(
        dict(
            item_idx=list(range(n)),
            article_id=list(range(100, 100 + n)),
            product_code=[i // 2 for i in range(n)],
            product_type_no=[i % 3 for i in range(n)],
        ),
        schema={k: pl.Int32 for k in ("item_idx", "article_id", "product_code", "product_type_no")},
    )
    history = (
        catalog.select("item_idx", "article_id")
        .with_columns(
            (pl.col("item_idx") % 3).alias("user_idx"),
            pl.lit(date(2020, 8, 1)).alias("t_dat"),
            pl.lit(0.25, dtype=pl.Float32).alias("price"),
        )
        .with_columns(pl.col("user_idx").cast(pl.String).alias("customer_id"))
    )
    cutoff = date(2020, 8, 26)
    identity = dict(
        als={**config["als"], "iterations": 2, "factors": 4},
        seed=42,
        threads=1,
        neighbors=config["item_to_item"],
    )
    users, settings = export_components(root, history.lazy(), catalog, cutoff, identity)
    data = np.random.default_rng(42).normal(size=(30, 20))
    # A tiny native ranker exercises the same serialization and inference interface.
    train = lgb.Dataset(data, label=[0, 1] * 15, group=[10] * 3, feature_name=list(EXTENDED))
    params = dict(objective="lambdarank", num_threads=1, min_data_in_leaf=1, verbosity=-1)
    lgb.train(params, train, num_boost_round=2).save_model(str(root / "ranker/model.txt"))
    schema = dict(features=list(EXTENDED), dtypes=[str(v) for v in EXTENDED.values()])
    (root / "ranker/feature_schema.json").write_text(json.dumps(schema))
    seal(
        root,
        dict(
            dataset_name="synthetic",
            snapshot_id="synthetic-1",
            source_experiment="E",
            selected_sources=list(SOURCES),
            source_run_id="fixture",
            als_settings=settings,
            item_settings=config["item_to_item"],
            hybrid=config["hybrid"],
            reranking=config["reranking"],
            model_version="synthetic/v1",
            ranker_sha256=train_digest(root / "ranker/model.txt"),
            feature_cutoff=str(cutoff),
            recommendation_as_of=str(cutoff),
            ranking_settings=params,
            training_data_fingerprint={"train": "example", "ranker_label": "example"},
            ranker_training_sha256="example",
        ),
        "v1",
        users,
        n,
    )
    return root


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
