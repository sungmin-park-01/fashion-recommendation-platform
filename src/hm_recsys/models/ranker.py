from collections import Counter
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from numpy.typing import NDArray

from hm_recsys.pipelines.ranking import FEATURES, KEYS


def matrix(
    rows: pl.DataFrame, features: dict[str, type[pl.DataType]] = FEATURES
) -> NDArray[np.float32]:
    columns = [name for name in rows.columns if name in features]
    if columns != list(features) or any(rows.schema[c] != features[c] for c in columns):
        raise ValueError("Unexpected feature order or types.")
    return rows.select(columns).to_numpy(order="c").astype(np.float32, copy=False)


def groups(rows: pl.DataFrame) -> NDArray[np.int32]:
    users = rows["user_idx"]
    if (
        not users.is_sorted()
        or users.null_count()
        or rows["item_idx"].null_count()
        or rows.select(KEYS).is_duplicated().any()
    ):
        raise ValueError("Expected contiguous sorted users and unique item pairs.")
    sizes = users.rle().struct.field("len").to_numpy().astype(np.int32)
    if not len(sizes) or sizes.sum() != rows.height or sizes.min() < 1 or sizes.max() > 100:
        raise ValueError("Invalid ranking group sizes.")
    return sizes


def fit_ranker(
    train: pl.DataFrame,
    valid: pl.DataFrame,
    params: dict[str, Any],
    settings: dict[str, Any],
    features: dict[str, type[pl.DataType]] = FEATURES,
) -> tuple[lgb.LGBMRanker, dict[str, Any]]:
    x, xv = matrix(train, features), matrix(valid, features)
    y, yv = train["target"].to_numpy(), valid["target"].to_numpy()
    g, gv = groups(train), groups(valid)
    history: dict[str, Any] = {}
    model = lgb.LGBMRanker(**params)
    model.fit(
        x,
        y,
        group=g,
        feature_name=list(features),
        eval_set=[(x, y), (xv, yv)],
        eval_names=["training", "validation"],
        eval_group=[g, gv],
        eval_at=settings["eval_at"],
        callbacks=[
            lgb.early_stopping(settings["stopping_rounds"], verbose=False),
            lgb.record_evaluation(history),
        ],
    )
    return model, history


def load_booster(path: Path, features: dict[str, type[pl.DataType]] = FEATURES) -> lgb.Booster:
    model = lgb.Booster(model_file=str(path))
    if model.feature_name() != list(features):
        raise ValueError("Saved model feature order mismatch.")
    return model


def ordered_scores(rows: pl.DataFrame, scores: NDArray[np.float64]) -> pl.DataFrame:
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model scores.")
    return (
        rows.with_columns(pl.Series("ranking_score", scores))
        .sort(
            [
                "user_idx",
                "ranking_score",
                "hybrid_rank" if "hybrid_rank" in rows else "als_rank",
                "article_id",
            ],
            descending=[False, True, False, False],
        )
        .with_columns(
            pl.col("article_id").cum_count().over("user_idx").cast(pl.Int16).alias("ranking_rank")
        )
    )


def select_positions(
    articles: list[int],
    products: list[int | None],
    categories: list[int | None],
    seen: set[int],
    rules: dict[str, Any],
) -> list[int]:
    selected: list[int] = []
    used: set[int] = set()
    product_counts: Counter[int | None] = Counter()
    category_counts: Counter[int | None] = Counter()
    for i, (article, product, category) in enumerate(
        zip(articles, products, categories, strict=True)
    ):
        if (
            article in seen
            or article in used
            or product_counts[product] >= rules["max_per_product_code"]
            or category_counts[category] >= rules["max_per_category"]
        ):
            continue
        selected.append(i)
        used.add(article)
        product_counts[product] += 1
        category_counts[category] += 1
        if len(selected) == rules["top_k"]:
            break
    return selected
