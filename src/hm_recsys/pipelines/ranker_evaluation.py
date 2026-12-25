from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hm_recsys.evaluation.metrics import USER_METRICS, eligible_metrics, score_user, summarize
from hm_recsys.models.ranker import matrix, ordered_scores, select_positions
from hm_recsys.pipelines.evaluate import _segment
from hm_recsys.pipelines.ranking import FEATURES

EXTRA = [
    "diversity_at_10",
    "recommendation_count",
    "fill_rate",
    "duplicate_rate",
    "seen_rate",
    "product_violation_rate",
    "category_violation_rate",
]


def list_metrics(
    articles: list[int],
    products: list[int | None],
    cats: list[int | None],
    seen: set[int],
    rules: dict[str, Any],
) -> dict[str, float]:
    n = len(articles)
    counts = Counter(cats)
    return dict(
        diversity_at_10=1 - sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))
        if n >= 2
        else 0.0,
        fewer_than_two=float(n < 2),
        recommendation_count=n,
        fill_rate=float(n == rules["top_k"]),
        duplicate_rate=(n - len(set(articles))) / max(1, n),
        seen_rate=sum(a in seen for a in articles) / max(1, n),
        product_violation_rate=sum(
            max(0, c - rules["max_per_product_code"]) for c in Counter(products).values()
        )
        / max(1, n),
        category_violation_rate=sum(max(0, c - rules["max_per_category"]) for c in counts.values())
        / max(1, n),
    )


def evaluate(
    booster: lgb.Booster,
    inputs: Path,
    output: Path,
    config: dict[str, Any],
    catalog: int,
    features: dict[str, type[pl.DataType]] = FEATURES,
    catalog_file: Path | None = None,
) -> dict[str, Any]:
    truth = pl.read_parquet(inputs / "truth.parquet")
    catalog_path = catalog_file or inputs / "validation_als/items.parquet"
    catalog_items = (
        set(pl.read_parquet(catalog_path)["article_id"]) if catalog_path.exists() else None
    )
    rows = pl.scan_parquet(inputs / "validation.parquet")
    rank = "hybrid_rank" if "hybrid_rank" in rows.collect_schema() else "als_rank"
    rules = config["reranking"]
    threads = config["resources"]["threads"]
    batch_size = config["ranker"]["batch_users"]
    if (
        batch_size < 1
        or rules["top_k"] != 10
        or min(rules["max_per_product_code"], rules["max_per_category"]) < 1
    ):
        raise ValueError("Invalid evaluation settings.")
    latencies = []
    pred_seconds = rerank_seconds = 0.0
    total_rows = 0
    parts = output / "parts"
    parts.mkdir(parents=True)
    for part, users in enumerate(truth.iter_slices(batch_size)):
        data = rows.filter(
            pl.col("user_idx").is_between(users["user_idx"][0], users["user_idx"][-1])
        ).collect()
        start = perf_counter()
        scores = (
            np.asarray(booster.predict(matrix(data, features), num_threads=threads))
            if data.height
            else np.empty(0)
        )
        ranked = ordered_scores(data, scores)
        pred_seconds += perf_counter() - start
        total_rows += ranked.height
        grouped = ranked.partition_by("user_idx", as_dict=True, maintain_order=True)
        batch_scores = []
        final_ranks: list[int | None] = []
        for user, relevant_list, purchases, seen_list in users.iter_rows():
            relevant, seen = set(relevant_list), set(seen_list or [])
            group = grouped.get((user,), ranked.head(0))
            articles = group["article_id"].to_list()
            products = group["product_code"].to_list()
            categories = group[rules["category_column"]].to_list()
            hits = set(articles) & relevant
            t = perf_counter()
            final = select_positions(articles, products, categories, seen, rules)
            rerank_seconds += perf_counter() - t
            ranks: list[int | None] = [None] * len(articles)
            for r, i in enumerate(final, 1):
                ranks[i] = r
            final_ranks.extend(ranks)
            # Measure isolated one-user inference separately from batch throughput.
            if articles:
                t = perf_counter()
                single = np.asarray(booster.predict(matrix(group, features), num_threads=threads))
                order = np.lexsort(
                    (group["article_id"].to_numpy(), group[rank].to_numpy(), -single)
                )
                select_positions(
                    [articles[i] for i in order],
                    [products[i] for i in order],
                    [categories[i] for i in order],
                    seen,
                    rules,
                )
                latencies.append(perf_counter() - t)
            for method, positions in [
                (
                    "retrieval" if rank == "hybrid_rank" else "als",
                    np.argsort(group[rank].to_numpy())[:10].tolist(),
                ),
                ("lightgbm", list(range(min(len(articles), 10)))),
                ("reranked", final),
            ]:
                top = [articles[i] for i in positions]
                metrics = score_user(top, relevant)
                metrics["recall_at_100"] = len(hits) / len(relevant)
                batch_scores.append(
                    dict(
                        model=method,
                        user_idx=user,
                        segment=_segment(purchases or 0),
                        top_10=top,
                        candidate_hit=bool(hits),
                        candidate_hits=len(hits),
                        actual_pairs=len(relevant),
                        candidate_ndcg=score_user(top, hits)["ndcg_at_10"] if hits else None,
                        **metrics,
                        **(
                            eligible_metrics(top, hits, relevant & catalog_items - seen)
                            if catalog_items is not None
                            else {}
                        ),
                        **list_metrics(
                            top,
                            [products[i] for i in positions],
                            [categories[i] for i in positions],
                            seen,
                            rules,
                        ),
                    )
                )
        ranked.select(
            "user_idx",
            "item_idx",
            "article_id",
            "als_score",
            "als_rank",
            "candidate_source",
            "ranking_score",
            "ranking_rank",
        ).with_columns(pl.Series("final_rank", final_ranks, dtype=pl.Int16)).write_parquet(
            parts / f"pred-{part}.parquet"
        )
        pl.DataFrame(
            batch_scores,
            schema_overrides={
                "top_10": pl.List(pl.Int32),
                "candidate_ndcg": pl.Float64,
                **(
                    {f"eligible_{k}": pl.Float64 for k in USER_METRICS}
                    if catalog_items is not None
                    else {}
                ),
            },
        ).write_parquet(parts / f"user-{part}.parquet")
    pred = pl.scan_parquet(parts / "pred-*.parquet").sort("user_idx", "ranking_rank")
    pred.sink_parquet(output / "validation_predictions.parquet")
    pred.filter(pl.col("final_rank").is_not_null()).sink_parquet(
        output / "reranked_recommendations.parquet"
    )
    pl.scan_parquet(parts / "user-*.parquet").sort("model", "user_idx").sink_parquet(
        output / "per_user.parquet"
    )
    scores_df = pl.read_parquet(output / "per_user.parquet")
    for segmented, file in [(False, "overall"), (True, "segments")]:
        keys = ["model", "segment"] if segmented else ["model"]
        extra = scores_df.group_by(keys).agg(
            pl.col(*EXTRA).mean(),
            pl.col("^eligible_.*$").mean(),
            pl.col("candidate_hit").sum().alias("candidate_hit_users"),
            pl.col("ndcg_at_10").filter(pl.col("candidate_hit")).mean().alias("ndcg_hit_users"),
            pl.col("candidate_ndcg").mean().alias("candidate_ndcg_hit_users"),
            pl.col("fewer_than_two").sum(),
            (pl.col("fill_rate") == 0).sum().alias("short_lists"),
        )
        summarize(scores_df, catalog, by_segment=segmented).join(extra, on=keys).write_csv(
            output / f"{file}.csv"
        )
    for path in parts.iterdir():
        path.unlink()
    parts.rmdir()
    return dict(
        batch_prediction_seconds=pred_seconds,
        greedy_seconds=rerank_seconds,
        batch_rows_per_second=total_rows / pred_seconds,
        individual_latency_users=len(latencies),
        individual_mean_ms=float(np.mean(latencies) * 1000),
        individual_p95_ms=float(np.percentile(latencies, 95) * 1000),
    )
