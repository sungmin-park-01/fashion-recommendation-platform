from itertools import combinations
from typing import Any

import polars as pl

from hm_recsys.pipelines.ranking import KEYS

SOURCES = ("als", "item_to_item", "recent_popularity", "global_popularity")
EXPERIMENTS = {
    "A": SOURCES[:1],
    "B": SOURCES[:2],
    "C": ("als", "recent_popularity"),
    "D": SOURCES[:3],
    "E": SOURCES,
}
HYBRID_FEATURES: dict[str, type[pl.DataType]] = {
    "rrf_score": pl.Float32,
    "hybrid_rank": pl.Int16,
    "source_count": pl.UInt8,
    "item_to_item_score": pl.Float32,
    "item_to_item_rank": pl.Int16,
    "recent_popularity_rank": pl.Int16,
    "global_popularity_rank": pl.Int16,
}


def fuse(pool: pl.LazyFrame, sources: tuple[str, ...], settings: dict[str, Any]) -> pl.LazyFrame:
    """Fuse one row per unseen user/item. The global list also supplies the fill tail."""
    k = settings["candidate_k"]
    ranks = [pl.col(f"{s}_rank") for s in sources]
    contributions = [
        (settings["weights"][s] / (settings["rrf_k"] + r.cast(pl.Float64))).fill_null(0)
        for s, r in zip(sources, ranks, strict=True)
    ]
    inactive = [s for s in SOURCES if s not in sources]
    return (
        pool.with_columns(
            pl.sum_horizontal(contributions).alias("rrf_score"),
            pl.min_horizontal(ranks).alias("_best"),
            pl.col("global_popularity_rank").alias("_fill_rank"),
        )
        .with_columns(pl.col("_best").is_null().alias("is_fallback"))
        .filter(~pl.col("is_fallback") | pl.col("_fill_rank").is_not_null())
        .with_columns(
            pl.when(pl.col("is_fallback"))
            .then(pl.col("_fill_rank"))
            .otherwise(pl.col("_best"))
            .alias("_tie"),
            *[pl.lit(None, dtype=pl.Int16).alias(f"{s}_rank") for s in inactive],
            *[
                pl.lit(None, dtype=pl.Float32).alias(f"{s}_score")
                for s in inactive
                if s in SOURCES[:2]
            ],
        )
        .sort(
            ["user_idx", "is_fallback", "rrf_score", "_tie", "item_idx"],
            descending=[False, False, True, False, False],
        )
        .with_columns(
            pl.col("item_idx").cum_count().over("user_idx").cast(pl.Int16).alias("hybrid_rank")
        )
        .filter(pl.col("hybrid_rank") <= k)
        .with_columns(
            pl.col("rrf_score").cast(pl.Float32),
            pl.sum_horizontal([r.is_not_null().cast(pl.UInt8) for r in ranks]).alias(
                "source_count"
            ),
            *[pl.col(f"{s}_rank").is_not_null().alias(f"is_{s}") for s in SOURCES],
        )
        .drop("_best", "_tie", "_fill_rank")
    )


def overlap(pool: pl.LazyFrame, positives: pl.LazyFrame) -> pl.DataFrame:
    joined = pool.join(
        positives.select(KEYS).unique().with_columns(pl.lit(True).alias("hit")), on=KEYS, how="left"
    )
    rows = []
    for a, b in combinations(SOURCES, 2):
        x, y = pl.col(f"{a}_rank").is_not_null(), pl.col(f"{b}_rank").is_not_null()
        counts = joined.group_by("user_idx").agg(
            (x & y).sum().alias("intersection"),
            (x | y).sum().alias("union"),
            (x & ~y).sum().alias("only_a"),
            (y & ~x).sum().alias("only_b"),
            (x & ~y & pl.col("hit")).sum().alias("positive_only_a"),
            (y & ~x & pl.col("hit")).sum().alias("positive_only_b"),
        )
        summary = (
            counts.select(
                pl.col("intersection", "union", "only_a", "only_b").mean(),
                (pl.col("intersection") / pl.col("union")).fill_nan(0).mean().alias("jaccard"),
                pl.col("positive_only_a", "positive_only_b").sum(),
            )
            .collect()
            .row(0, named=True)
        )
        rows.append(dict(source_a=a, source_b=b, **summary))
    return pl.DataFrame(rows)
