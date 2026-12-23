from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import yaml

from hm_recsys.data.sample import build_sample_snapshot


def _write_config(root: Path) -> Path:
    base_config = {
        "project": {"name": "test-recsys", "random_seed": 42},
        "paths": {
            "bronze_dir": str(root / "bronze"),
            "silver_dir": str(root / "silver"),
            "manifest_dir": str(root / "manifests"),
        },
    }
    small_config = {
        "extends": "base.yaml",
        "split": {
            "end_date": "2020-02-15",
            "label_weeks": 1,
            "validation_weeks": 1,
            "test_weeks": 1,
        },
        "sample": {
            "name": "small",
            "users": 4,
            "max_items": 3,
            "max_transactions": 8,
            "random_seed": 42,
        },
    }

    config_dir = root / "configs"
    config_dir.mkdir(parents=True)
    (config_dir / "base.yaml").write_text(yaml.safe_dump(base_config), encoding="utf-8")
    config_path = config_dir / "data_small.yaml"
    config_path.write_text(yaml.safe_dump(small_config), encoding="utf-8")
    return config_path


def _write_bronze_data(root: Path) -> None:
    bronze_dir = root / "bronze"
    bronze_dir.mkdir(parents=True)

    customers = pl.DataFrame(
        {
            "customer_id": [f"customer-{index}" for index in range(6)],
            "FN": [1, 0, 1, 0, 1, 0],
            "Active": [1, 1, 1, 1, 1, 1],
            "club_member_status": ["ACTIVE"] * 6,
            "fashion_news_frequency": ["Regularly"] * 6,
            "age": [20, 21, 22, 23, 24, 25],
            "postal_code": [f"postal-{index}" for index in range(6)],
        }
    )
    articles = pl.DataFrame(
        {
            "article_id": [101, 102, 103, 104, 105],
            "product_code": [1, 1, 2, 2, 3],
            "prod_name": ["A", "B", "C", "D", "E"],
        }
    )
    transactions = pl.DataFrame(
        {
            "t_dat": [
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
                "2020-01-05",
                "2020-01-06",
                "2020-01-07",
                "2020-01-08",
                "2020-01-09",
                "2020-01-10",
                "2020-01-11",
                "2020-01-12",
            ],
            "customer_id": [
                "customer-0",
                "customer-0",
                "customer-1",
                "customer-1",
                "customer-2",
                "customer-2",
                "customer-3",
                "customer-3",
                "customer-4",
                "customer-4",
                "customer-5",
                "customer-5",
            ],
            "article_id": [101, 102, 101, 103, 101, 104, 102, 103, 101, 105, 102, 104],
            "price": [0.1] * 12,
            "sales_channel_id": [1] * 12,
        }
    ).with_columns(pl.col("t_dat").str.to_date())

    customers.write_parquet(bronze_dir / "customers.parquet")
    articles.write_parquet(bronze_dir / "articles.parquet")
    transactions.write_parquet(bronze_dir / "transactions.parquet")


def test_build_sample_snapshot_is_valid_and_reproducible(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    _write_bronze_data(tmp_path)

    manifest_path = build_sample_snapshot(config_path)
    manifest_first = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot_dir = tmp_path / "silver" / "small"

    user_mapping_first = pl.read_parquet(snapshot_dir / "user_mapping.parquet")
    item_mapping_first = pl.read_parquet(snapshot_dir / "item_mapping.parquet")
    transactions = pl.read_parquet(snapshot_dir / "transactions.parquet")
    customers = pl.read_parquet(snapshot_dir / "customers.parquet")
    articles = pl.read_parquet(snapshot_dir / "articles.parquet")

    assert user_mapping_first.get_column("user_idx").to_list() == list(
        range(user_mapping_first.height)
    )
    assert item_mapping_first.get_column("item_idx").to_list() == list(
        range(item_mapping_first.height)
    )
    assert transactions.height <= 8
    assert item_mapping_first.height <= 3
    assert transactions.join(
        customers.select("customer_id"), on="customer_id", how="anti"
    ).is_empty()
    assert transactions.join(articles.select("article_id"), on="article_id", how="anti").is_empty()
    assert transactions.get_column("user_idx").null_count() == 0
    assert transactions.get_column("item_idx").null_count() == 0

    build_sample_snapshot(config_path, overwrite=True)
    manifest_second = json.loads(manifest_path.read_text(encoding="utf-8"))
    user_mapping_second = pl.read_parquet(snapshot_dir / "user_mapping.parquet")
    item_mapping_second = pl.read_parquet(snapshot_dir / "item_mapping.parquet")

    assert manifest_first["snapshot_id"] == manifest_second["snapshot_id"]
    assert user_mapping_first.equals(user_mapping_second)
    assert item_mapping_first.equals(item_mapping_second)


def test_fixed_cutoff_isolates_history_and_preserves_raw_truth(tmp_path: Path) -> None:
    from datetime import date

    import pytest

    from hm_recsys.data.split import build_temporal_splits
    from hm_recsys.models.popularity import Popularity
    from hm_recsys.pipelines.ranking import feature_tables

    config_path = _write_config(tmp_path)
    config = yaml.safe_load(config_path.read_text())
    config["paths"] = {"gold_dir": str(tmp_path / "gold")}
    config["sample"].update(users=6, max_items=2, max_transactions=4)
    config_path.write_text(yaml.safe_dump(config))
    _write_bronze_data(tmp_path)
    path = tmp_path / "bronze/transactions.parquet"
    original = pl.read_parquet(path)
    cutoff = date(2020, 1, 26)
    future = original.head(3).with_columns(
        pl.Series("t_dat", [cutoff, date(2020, 2, 2), date(2020, 2, 9)]),
        pl.lit("customer-5").alias("customer_id"),
        pl.lit(999, dtype=original.schema["article_id"]).alias("article_id"),
    )
    silver = tmp_path / "silver/small"
    features = pl.DataFrame({"article_id": [101, 102], "product_type_no": [1, 2]}).lazy()

    def build(extra: pl.DataFrame) -> tuple[str, list[pl.DataFrame], list[int]]:
        pl.concat([original, extra]).write_parquet(path)
        manifest = json.loads(build_sample_snapshot(config_path, overwrite=True).read_text())
        build_temporal_splits(config_path, overwrite=True)
        train = pl.read_parquet(tmp_path / "gold/small/splits/train.parquet")
        tables = feature_tables(train.lazy(), features, cutoff, [7, 28])
        assert train.height == 4 and train["t_dat"].max() < cutoff
        saved = pl.read_parquet(silver / "future.parquet")
        assert saved.height == extra.height and saved["item_idx"].null_count() == extra.height
        valid = pl.read_parquet(tmp_path / "gold/small/splits/validation.parquet")
        assert valid["article_id"].to_list() == [999]
        frames = [
            train,
            *[pl.read_parquet(silver / f"{k}_mapping.parquet") for k in ("user", "item")],
            tables[0].sort("user_idx").collect(),
            tables[1].sort("item_idx").collect(),
        ]
        return manifest["snapshot_id"], frames, Popularity.fit(train.lazy()).global_items

    first, before, ranks = build(future)
    burst = future.head(1).with_columns(
        pl.lit(1000, dtype=original.schema["article_id"]).alias("article_id")
    )
    formerly_unpopular = burst.with_columns(
        pl.lit(105, dtype=original.schema["article_id"]).alias("article_id")
    )
    changed, after, changed_ranks = build(pl.concat([future, *[burst, formerly_unpopular] * 100]))
    assert first != changed and ranks == changed_ranks
    assert all(a.equals(b) for a, b in zip(before, after, strict=True))
    manifest_path = tmp_path / "manifests/small_snapshot.json"
    saved_manifest = manifest_path.read_text()
    metadata = json.loads(saved_manifest)
    metadata["split_dates"]["label_start"] = "2020-01-27"
    manifest_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fingerprint"):
        build_temporal_splits(config_path, overwrite=True)
    manifest_path.write_text(saved_manifest)
    # Changing only the saved data must invalidate its manifest.
    future.write_parquet(silver / "future.parquet")
    with pytest.raises(ValueError, match="fingerprint"):
        build_temporal_splits(config_path, overwrite=True)
