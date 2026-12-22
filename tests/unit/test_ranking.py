from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from hm_recsys.pipelines.ranking import (
    FEATURES,
    ORDER,
    checked_mapping,
    feature_tables,
    quality,
    ranking_rows,
)


def test_temporal_ranking(tmp_path: Path) -> None:
    cutoff = date(2020, 8, 12)
    train = pl.DataFrame(
        {
            "user_idx": [5, 5, 5, 5, 9, 5],
            "item_idx": [2, 2, 4, 4, 7, 7],
            "article_id": [12, 12, 14, 14, 17, 17],
            "price": [1.0, 3.0, 2.0, 2.0, 8.0, 999.0],
            "t_dat": [cutoff - timedelta(days=i) for i in [29, 28, 7, 1, 8, 0]],
        },
        schema_overrides={"user_idx": pl.Int32, "item_idx": pl.Int32, "price": pl.Float32},
    ).lazy()
    articles = pl.DataFrame({"article_id": [12, 14, 17], "product_type_no": [9, 3, 3]}).lazy()
    users, items = feature_tables(train, articles, cutoff, [7, 28])
    candidates = pl.DataFrame(
        {
            "user_idx": [9, 5, 9],
            "item_idx": [4, 7, 2],
            "rank": [2, 1, 1],
            "score": [None, 0.2, 0.9],
            "candidate_source": ["global_popularity", "als", "als"],
        },
        schema_overrides={"user_idx": pl.Int32, "item_idx": pl.Int32},
    ).lazy()
    labels = (
        pl.DataFrame(
            {"user_idx": [5, 5, 9], "item_idx": [7, 7, 88]},
            schema_overrides={"user_idx": pl.Int32, "item_idx": pl.Int32},
        )
        .lazy()
        .unique()
    )

    def build() -> pl.DataFrame:
        return ranking_rows(candidates, users, items, labels, list(FEATURES)).sort(ORDER).collect()

    rows = build()
    assert_frame_equal(rows, build())
    assert rows.select("user_idx", "item_idx", "als_rank", "target").rows() == [
        (5, 7, 1, 1),
        (9, 2, 1, 0),
        (9, 4, 2, 0),
    ]
    assert rows.select(list(FEATURES)[:11]).row(0) == (4, 2, 3, 2, 2.0, 1, 0, 1, 8.0, 1, 6.0)
    assert rows["als_score"].to_list() == [pytest.approx(0.2), pytest.approx(0.9), None]
    assert rows["item_recent_7d_popularity"].to_list() == [0, 0, 2]
    assert rows["category_match"].to_list() == [1, 0, 1]
    for col, dtype in FEATURES.items():
        assert rows.schema[col] == dtype
    assert rows.schema["target"] == pl.Int8
    out = tmp_path / "rows.parquet"
    rows.drop("missing_category").write_parquet(out)
    saved = pl.scan_parquet(out)
    assert_frame_equal(saved.collect(), rows.drop("missing_category"))
    history = train.filter(pl.col("t_dat") < cutoff)
    stats = quality(saved, 3, 100, 2, history)
    assert (
        stats["users_without_positive"],
        stats["positive_rows"],
        stats["missed_label_pairs"],
    ) == (1, 1, 1)
    with pytest.raises(ValueError, match="cardinality"):
        quality(saved, 4, 100, 2, history)
    with pytest.raises(ValueError, match="too many"):
        quality(saved, 3, 1, 2, history)
    with pytest.raises(ValueError, match="Duplicate"):
        quality(pl.concat([saved, saved]), 6, 100, 2, history)
    with pytest.raises(ValueError, match="both target"):
        quality(saved.with_columns(pl.lit(0).alias("target")), 3, 100, 2, history)


def test_mapping_requires_original_id_pair(tmp_path: Path) -> None:
    mapping = pl.DataFrame({"customer_id": ["b", "a"], "user_idx": [0, 4]})
    mapping.write_parquet(tmp_path / "user_mapping.parquet")
    result = checked_mapping(tmp_path, "customer_id", "user_idx", mapping.lazy()).collect()
    assert result.filter(pl.col("customer_id") == "a")["user_idx"].item() == 4
    with pytest.raises(ValueError, match="disagree"):
        checked_mapping(
            tmp_path,
            "customer_id",
            "user_idx",
            mapping.lazy().with_columns(pl.col("user_idx").reverse()),
        )
