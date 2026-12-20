from collections.abc import Collection
from dataclasses import dataclass
from datetime import timedelta
from itertools import islice

import polars as pl


@dataclass
class Popularity:
    global_items: list[int]
    recent_items: list[int]

    @classmethod
    def fit(cls, train: pl.LazyFrame) -> "Popularity":
        cutoff = train.select(pl.col("t_dat").max()).collect().item()
        if cutoff is None:
            raise ValueError("Train split is empty.")
        counts = (
            train.group_by("article_id")
            .agg(
                pl.len().alias("total"),
                (pl.col("t_dat") >= cutoff - timedelta(days=27)).sum().alias("recent"),
            )
            .collect(engine="streaming")
        )
        global_items = counts.sort("total", "article_id", descending=[True, False])[
            "article_id"
        ].to_list()
        recent = counts.filter(pl.col("recent") > 0).sort(
            "recent", "article_id", descending=[True, False]
        )
        recent_items = list(dict.fromkeys([*recent["article_id"], *global_items]))
        return cls(global_items, recent_items)

    def recommend(self, seen: Collection[int], *, recent: bool, k: int = 100) -> list[int]:
        ranking = self.recent_items if recent and seen else self.global_items
        return list(islice((item for item in ranking if item not in seen), k))
