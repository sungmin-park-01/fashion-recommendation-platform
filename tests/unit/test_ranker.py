from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hm_recsys.config import load_config
from hm_recsys.models.ranker import (
    fit_ranker,
    groups,
    load_booster,
    matrix,
    ordered_scores,
    select_positions,
)
from hm_recsys.pipelines.ranker_data import label_coverage, training_groups, validate_period
from hm_recsys.pipelines.ranker_evaluation import evaluate, list_metrics
from hm_recsys.pipelines.ranking import FEATURES


def fixture() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_idx": np.repeat(np.arange(6), 6),
            "item_idx": np.tile(np.arange(6), 6),
            **{k: np.tile(np.arange(1, 7), 6) for k in FEATURES},
            "article_id": np.tile(np.arange(6), 6),
            "product_code": np.tile(np.arange(6), 6),
            "product_type_no": np.tile(np.arange(6), 6),
            "target": [0] * 6 + [1] * 6 + [1, 0, 0, 0, 0, 0] * 4,
            "candidate_source": [0] * 36,
        },
        schema_overrides={**FEATURES, "target": pl.Int8},
    )


def test_group_and_temporal_contracts() -> None:
    f = fixture()
    tr, s = training_groups(f.lazy())
    assert groups(tr).tolist() == [6] * 4 and s["all_zero"] == s["all_one"] == 1
    for bad in [tr.reverse(), pl.concat([tr, tr])]:
        with pytest.raises(ValueError):
            groups(bad)
    for bad in [
        tr.select(reversed(tr.columns)),
        tr.with_columns(pl.col("als_rank").cast(pl.Int64)),
    ]:
        with pytest.raises(ValueError):
            matrix(bad)
    d = date(2020, 1, 1)
    with pytest.raises(ValueError):
        validate_period(pl.DataFrame({"t_dat": [d]}).lazy(), None, d, 1)


def test_missing_reasons_disjoint() -> None:
    def pairs(vals: list[tuple[int, int]]) -> pl.LazyFrame:
        return pl.DataFrame(vals, schema=["user_idx", "item_idx"], orient="row").lazy()

    history = pairs([(0, 1), (1, 2), (2, 3)])
    labels = pairs([(0, 1), (0, 2), (0, 3), (0, 4), (5, 4)])
    rows = pairs([(0, 2)]).with_columns(pl.lit(1).alias("target"))
    stats = label_coverage(history, labels, rows)
    assert stats == dict(
        cold_user=1,
        cold_item=1,
        previously_purchased=1,
        eligible_als_miss=1,
        total=5,
        included=1,
        eligible=2,
        overall_rate=0.2,
        eligible_rate=0.5,
    )


def test_greedy_and_diversity() -> None:
    rules = load_config("configs/base.yaml")["reranking"]
    articles = [9, 1, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    picked = select_positions(
        articles, [9, 1, 2, 1, *range(3, 15)], [0] * 8 + list(range(8)), {9}, rules
    )
    assert len(picked) == 10 and picked[:4] == [1, 4, 5, 6]
    assert select_positions([1, 2], [None, None], [None, None], set(), rules) == [0]
    for cats, value in [([1, 1, 2], 2 / 3), ([1, 1], 0), ([1, 2], 1), ([1], 0)]:
        a = list(range(len(cats)))
        assert list_metrics(a, a, cats, set(), rules)["diversity_at_10"] == pytest.approx(value)
    rows = fixture().head(3).with_columns(pl.lit(1).alias("als_rank"))
    assert ordered_scores(rows, np.array([0.0, 1.0, 1.0]))["article_id"].to_list() == [1, 2, 0]


def test_fit_reload_and_shared_evaluation(tmp_path: Path) -> None:
    f = fixture()
    train, _ = training_groups(f.lazy())
    cfg = load_config("configs/data_small.yaml")
    cfg["ranker"]["stopping_rounds"] = 3
    model, hist = fit_ranker(
        train,
        f,
        dict(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=40,
            n_jobs=1,
            min_child_samples=1,
            verbosity=-1,
        ),
        cfg["ranker"],
    )
    assert 0 < model.best_iteration_ < 40 and len(hist["validation"]["ndcg@10"]) < 40
    model.booster_.save_model(str(tmp_path / "model.txt"))
    booster = load_booster(tmp_path / "model.txt")
    np.testing.assert_allclose(model.booster_.predict(matrix(f)), booster.predict(matrix(f)))
    f.write_parquet(tmp_path / "validation.parquet")
    pl.DataFrame(
        {
            "user_idx": list(range(7)),
            "relevant": [[0, 20]] * 7,
            "seen": [[]] * 7,
            "purchases": [0] * 7,
        }
    ).write_parquet(tmp_path / "truth.parquet")
    evaluate(booster, tmp_path, tmp_path / "eval", cfg, 6)
    overall = pl.read_csv(tmp_path / "eval/overall.csv")
    assert overall["users"].to_list() == [7] * 3
    assert overall["candidate_hit_users"].to_list() == [6] * 3
    als = overall.filter(pl.col("model") == "als").row(0, named=True)
    assert als["recall_at_100"] == pytest.approx(3 / 7)
    assert als["coverage_at_10"] == 1 and als["recall_at_10"] == pytest.approx(3 / 7)
    assert als["ndcg_at_10"] == pytest.approx(6 / 7 / (1 + 1 / np.log2(3)))
    assert pl.read_parquet(tmp_path / "eval/per_user.parquet").height == 21
    assert pl.read_csv(tmp_path / "eval/segments.csv")["segment"].unique().to_list() == ["cold"]
