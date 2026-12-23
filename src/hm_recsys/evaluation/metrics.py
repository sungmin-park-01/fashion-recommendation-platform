from collections.abc import Sequence, Set
from math import log2

import polars as pl

DISCOUNTS = tuple(1 / log2(rank + 1) for rank in range(1, 11))
USER_METRICS = ("recall_at_100", "recall_at_10", "ndcg_at_10", "hit_rate_at_10")


def score_user(ranking: Sequence[int], relevant: Set[int]) -> dict[str, float]:
    """Score a unique ranked list against binary validation relevance."""
    if not relevant:
        raise ValueError("Expected at least one relevant item.")
    hits = [item in relevant for item in ranking[:100]]
    hits10 = hits[:10]
    dcg = sum(weight for weight, hit in zip(DISCOUNTS, hits10, strict=False) if hit)
    return {
        "recall_at_100": sum(hits) / len(relevant),
        "recall_at_10": sum(hits10) / len(relevant),
        "ndcg_at_10": dcg / sum(DISCOUNTS[: len(relevant)]),
        "hit_rate_at_10": float(any(hits10)),
    }


def eligible_metrics(
    ranking: Sequence[int], candidate_hits: Set[int], eligible: Set[int]
) -> dict[str, float | None]:
    scores = score_user(ranking, eligible) if eligible else {}
    if eligible:
        scores["recall_at_100"] = len(candidate_hits & eligible) / len(eligible)
    return {f"eligible_{metric}": scores.get(metric) for metric in USER_METRICS}


def summarize(scores: pl.DataFrame, catalog_size: int, *, by_segment: bool) -> pl.DataFrame:
    """Macro-average user scores and count distinct recommended catalog items."""
    groups = ["model", "segment"] if by_segment else ["model"]
    return (
        scores.group_by(groups)
        .agg(
            pl.len().alias("users"),
            pl.col(*USER_METRICS).mean(),
            (
                pl.col("top_10").list.explode(keep_nulls=False, empty_as_null=False).n_unique()
                / catalog_size
            ).alias("coverage_at_10"),
        )
        .sort(groups)
    )
