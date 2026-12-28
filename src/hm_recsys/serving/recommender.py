from itertools import islice
from typing import Any

import numpy as np
import polars as pl

from hm_recsys.features.ranking import FEATURES, request_features
from hm_recsys.models.hybrid import POOL_SCHEMA, SOURCES, fuse, pool_rows
from hm_recsys.models.ranker import matrix, ordered_scores, select_positions
from hm_recsys.serving.bundle import EXTENDED, ModelBundle


class Recommender:
    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle

    def infer(self, customer_id: str) -> tuple[pl.DataFrame, pl.DataFrame, list[int]]:
        """Return source evidence, scored candidates and constrained row positions."""
        b = self.bundle
        m = b.manifest
        row = b.user_rows.get(customer_id)
        user = b.users.slice(row, 1) if row is not None else b.users.head(0)
        idx = user["user_idx"].item() if user.height else -1
        seen: set[int] = set()
        if customer_id in b.als.user_indices:
            start, end = b.als.matrix.indptr[idx : idx + 2]
            seen = {b.als.article_by_idx[i] for i in b.als.matrix.indices[start:end]}
        pure, scores, _ = b.als.recommend(customer_id)
        neighbors, sims = b.neighbors.scored(seen)
        h = m["hybrid"]
        recent = (
            list(islice((i for i in b.recent if i not in seen), h["source_k"]))
            if ("recent_popularity" in m["selected_sources"])
            else []
        )
        popular = list(islice((i for i in b.als.global_items if i not in seen), h["source_k"]))
        rows = pool_rows(
            idx, pure, scores, neighbors, sims, recent, popular, b.item_indices, seen, h["source_k"]
        )
        pool = pl.DataFrame(rows, schema=POOL_SCHEMA, orient="row")
        candidates = fuse(pool.lazy(), tuple(m["selected_sources"]), h).collect()
        if candidates.is_empty():
            return pool, candidates, []
        metadata = b.catalog[candidates["item_idx"].to_list()]
        user_values = user.row(0, named=True) if user.height else {}
        columns = [
            name for name in user.columns if name not in ("user_idx", "customer_id", "in_als")
        ]
        data = (
            candidates.hstack(metadata.drop("item_idx"))
            .with_columns(
                [
                    pl.lit(user_values.get(name), dtype=user.schema[name]).alias(name)
                    for name in columns
                ]
            )
            .with_columns(*request_features())
            .with_columns(
                pl.col(
                    "user_purchase_count",
                    "user_recent_7d_count",
                    "user_recent_28d_count",
                    "user_unique_item_count",
                ).fill_null(0)
            )
        )
        data = data.with_columns(pl.col(k).cast(dtype) for k, dtype in FEATURES.items())
        x = matrix(data.select(list(EXTENDED)), EXTENDED)
        ranked = ordered_scores(data, np.asarray(b.ranker.predict(x, num_threads=1)))
        rules = m["reranking"]
        positions = select_positions(
            ranked["article_id"].to_list(),
            ranked["product_code"].to_list(),
            ranked[rules["category_column"]].to_list(),
            seen,
            rules,
        )
        return pool, ranked, positions

    def recommend(self, customer_id: str, k: int = 10) -> list[dict[str, Any]]:
        m = self.bundle.manifest
        if not 1 <= k <= m["reranking"]["top_k"]:
            raise ValueError("k must be between one and the bundle top_k.")
        _, ranked, positions = self.infer(customer_id)
        result = []
        for rank, i in enumerate(positions[:k], 1):
            r = ranked.row(i, named=True)
            result.append(
                dict(
                    article_id=r["article_id"],
                    rank=rank,
                    ranking_score=r["ranking_score"],
                    sources=[s for s in SOURCES if r[f"is_{s}"]],
                    is_fallback=r["is_fallback"],
                    model_version=m["model_version"],
                )
            )
        return result
