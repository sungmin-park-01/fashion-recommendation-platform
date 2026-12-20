from datetime import date, timedelta
from math import log2
from pathlib import Path

import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from hm_recsys.cli import app
from hm_recsys.evaluation.metrics import score_user
from hm_recsys.models.popularity import Popularity


def test_hand_calculated_scores() -> None:
    # Hits at ranks 1, 3, 100, and 101.
    scores = score_user(list(range(1, 102)), {1, 3, 100, 101})
    assert scores == pytest.approx(
        {
            "recall_at_100": 3 / 4,
            "recall_at_10": 2 / 4,
            "ndcg_at_10": (1 + 0.5) / (1 + 1 / log2(3) + 0.5 + 1 / log2(5)),
            "hit_rate_at_10": 1,
        }
    )
    assert all(value == 0 for value in score_user([], {1}).values())


def test_rankings_fallback_and_seen_items() -> None:
    end = date(2020, 4, 30)
    train = pl.DataFrame(
        {
            "article_id": [4, 4, 4, 2, 1, 3],
            "t_dat": [end - timedelta(days=28)] * 3 + [end, end - timedelta(days=27), end],
        }
    )
    for frame in [train, train.reverse()]:
        model = Popularity.fit(frame.lazy())
        assert model.recommend(set(), recent=True) == [4, 1, 2, 3]
        assert model.recommend({2}, recent=True) == [1, 3, 4]
        assert model.recommend({2}, recent=False, k=2) == [4, 1]
        assert model.recommend({1, 2, 3, 4}, recent=True) == []


def test_evaluate_cli_with_only_train_and_validation(tmp_path: Path) -> None:
    splits = tmp_path / "gold/small/splits"
    splits.mkdir(parents=True)
    pl.DataFrame(
        {
            "customer_id": ["warm", "other", "other"],
            "article_id": [1, 2, 3],
            "t_dat": [date(2020, 1, 1)] * 3,
        }
    ).write_parquet(splits / "train.parquet")
    pl.DataFrame(
        {
            "customer_id": ["warm", "warm", "cold", "cold"],
            "article_id": [1, 2, 4, 4],
        }
    ).write_parquet(splits / "validation.parquet")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {"gold_dir": str(tmp_path / "gold"), "artifact_dir": str(tmp_path)},
                "sample": {"name": "small"},
            }
        )
    )
    result = CliRunner().invoke(app, ["evaluate", "-c", str(config)])
    assert result.exit_code == 0, result.exception
    (output,) = (tmp_path / "small/evaluation").iterdir()
    scores = pl.read_parquet(output / "per_user.parquet")
    assert scores.height == 4
    overall = pl.read_csv(output / "overall.csv")
    assert overall["recall_at_100"].to_list() == [0.25, 0.25]
    assert overall["coverage_at_10"].to_list() == [1, 1]
    segments = pl.read_csv(output / "segments.csv")
    assert segments.filter(pl.col("segment") == "1-5")["coverage_at_10"].to_list() == [2 / 3] * 2
