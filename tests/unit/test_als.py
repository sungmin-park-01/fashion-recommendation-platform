import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from scipy.sparse import isspmatrix_csr

from hm_recsys.config import load_config
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.pipelines.als import CANDIDATE_SCHEMA, generate_candidates, latency_stats, train_als
from hm_recsys.pipelines.evaluate import evaluate_models
from hm_recsys.pipelines.item_to_item import train_digest, train_item_to_item


def transactions() -> pl.DataFrame:
    rows = [(0, 0), (0, 0), *[(2, i) for i in range(2, 108)]]
    return pl.DataFrame(
        rows, schema={"user_idx": pl.Int32, "item_idx": pl.Int32}, orient="row"
    ).with_columns(
        pl.col("user_idx").cast(pl.String).alias("customer_id"),
        (200 - pl.col("item_idx")).alias("article_id"),
        pl.lit(date(2020, 1, 1)).alias("t_dat"),
    )


def test_binary_fit_rank_filters_and_reload(tmp_path: Path) -> None:
    frame = transactions()
    path = tmp_path / "train.parquet"
    frame.write_parquet(path)
    model = ALSModel.fit(frame.lazy(), ALSSettings(4, 0.05, 20, 2, 100, 42, 1))
    assert isspmatrix_csr(model.matrix)
    assert model.matrix.shape == (3, 108)
    assert model.matrix.nnz == frame.height - 1
    assert model.matrix.dtype == model.solver.item_factors.dtype == np.float32
    assert model.matrix.indices.dtype == model.matrix.indptr.dtype == np.int32
    assert np.all(model.matrix.data == 1)
    model.solver.item_factors[:] = 1
    pure, scores, fill = model.recommend("0")
    assert len(set(pure)) == len(pure) == 100 and pure == sorted(pure)
    assert not {200, 199}.intersection(pure)
    assert fill == []
    assert model.recommend("cold") == ([], [], model.global_items[:100])
    directory = tmp_path / "model"
    model.save(directory, train_digest(path))
    restored = ALSModel.load(directory, path).recommend("0")
    assert restored[0] == pure and restored[2] == fill
    np.testing.assert_allclose(restored[1], scores, atol=1e-6)
    model.solver.item_factors[2:] = np.nan
    model.solver.item_factors[2] = 1
    pure, _, fill = model.recommend("0")
    assert pure == [198]
    assert len(set(pure + fill)) == 100
    assert 200 not in fill and 199 not in fill
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different train"):
        ALSModel.load(directory, path)


def test_candidate_files_metrics_and_latency(tmp_path: Path) -> None:
    config = load_config("configs/data_small.yaml")
    config["paths"].update(
        gold_dir=str(tmp_path / "gold"),
        artifact_dir=str(tmp_path / "out"),
        report_dir=str(tmp_path / "reports"),
    )
    config["als"].update(factors=4, iterations=2)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    splits = tmp_path / "gold/small/splits"
    splits.mkdir(parents=True)
    transactions().write_parquet(splits / "train.parquet")
    pl.DataFrame({"customer_id": ["cold", "2"], "article_id": [200, 200]}).write_parquet(
        splits / "validation.parquet"
    )
    model = train_als(cfg)
    output = generate_candidates(cfg, model)
    candidates = pl.read_parquet(output / "*.parquet")
    assert candidates.schema == CANDIDATE_SCHEMA
    cold = candidates.filter(pl.col("customer_id") == "cold")
    assert cold["score"].null_count() == cold.height == 100
    assert cold["candidate_source"].unique().to_list() == ["global_popularity"]
    assert cold["rank"].to_list() == list(range(1, 101))
    report = json.loads(next((tmp_path / "reports").glob("*generate*.json")).read_text())
    assert report["fallback_user_rate"] == 0.5
    assert report["p95_ms"] >= report["mean_ms"] > 0
    assert latency_stats([0.001, 0.003]) == pytest.approx(
        {"generation_seconds": 0.004, "mean_ms": 2, "p95_ms": 2.9}
    )
    evaluation = evaluate_models(cfg, train_item_to_item(cfg), als_dir=model)
    overall = pl.read_csv(evaluation / "overall.csv")
    assert overall.height == 6
    assert overall.filter(pl.col("model") == "als_filled")["recall_at_100"].item() == 1
    assert overall.filter(pl.col("model") == "als_pure")["recall_at_100"].item() == 0.5


def test_same_train_bytes_from_another_snapshot_rejected(tmp_path: Path) -> None:
    from hm_recsys.pipelines.item_to_item import bind_model_snapshot, check_model_snapshot

    train = tmp_path / "train.parquet"
    model = tmp_path / "model"
    model.mkdir()
    (tmp_path / "snapshot_id").write_text("first")
    bind_model_snapshot(train, model)
    check_model_snapshot(train, model)
    (tmp_path / "snapshot_id").write_text("changed-future")
    with pytest.raises(ValueError, match="snapshot"):
        check_model_snapshot(train, model)
