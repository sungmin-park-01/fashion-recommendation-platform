from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, load_npz, save_npz  # type: ignore[import-untyped]

from hm_recsys.models.popularity import Popularity


@dataclass(frozen=True)
class ItemSettings:
    top_k_neighbors: int
    candidates_per_user: int
    block_size: int

    def __post_init__(self) -> None:
        if not 1 <= self.top_k_neighbors <= 50 or not 1 <= self.candidates_per_user <= 100:
            raise ValueError("Expected 1-50 neighbors and 1-100 candidates.")
        if self.block_size < 1:
            raise ValueError("block_size must be positive.")


def binary_interactions(train: pl.LazyFrame) -> csr_matrix:
    pairs = train.select("user_idx", "item_idx").unique().collect(engine="streaming")
    if pairs.is_empty():
        raise ValueError("Train split is empty.")
    return csr_matrix(
        (
            np.ones(pairs.height, dtype=np.float32),
            (pairs["user_idx"].to_numpy(), pairs["item_idx"].to_numpy()),
        )
    )


def _neighbors(
    matrix: csr_matrix, articles: NDArray[np.int32], settings: ItemSettings
) -> csr_matrix:
    items = matrix.T.tocsr()
    n = items.shape[0]
    norms = np.sqrt(np.diff(items.indptr).astype(np.float32))
    capacity = n * settings.top_k_neighbors
    values = np.empty(capacity, dtype=np.float32)
    columns = np.empty(capacity, dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int32)
    used = 0
    # Keep even small catalogs below a full similarity product.
    step = min(settings.block_size, max(1, n - 1))
    for start in range(0, n if n > 1 else 0, step):
        block = items[start : start + step] @ matrix
        for local in range(block.shape[0]):
            row = start + local
            left, right = block.indptr[local : local + 2]
            indices = block.indices[left:right]
            keep = indices != row
            ids = indices[keep]
            scores = block.data[left:right][keep] / (norms[row] * norms[ids])
            order = np.lexsort((articles[ids], -scores))[: settings.top_k_neighbors]
            end = used + len(order)
            columns[used:end] = ids[order]
            values[used:end] = scores[order]
            offsets[row + 1] = end
            used = end
        del block
    return csr_matrix((values[:used], columns[:used], offsets), shape=(n, n))


@dataclass
class ItemToItem:
    neighbors: csr_matrix
    mapping: pl.DataFrame
    global_items: list[int]
    settings: ItemSettings
    _indices: dict[int, int] = field(init=False)
    _articles: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        self._articles = dict(self.mapping.select("item_idx", "article_id").iter_rows())
        self._indices = {article: idx for idx, article in self._articles.items()}

    @classmethod
    def fit(cls, train: pl.LazyFrame, settings: ItemSettings) -> ItemToItem:
        matrix = binary_interactions(train)
        mapping = train.select("item_idx", "article_id").unique().sort("item_idx").collect()
        articles = np.zeros(matrix.shape[1], dtype=np.int32)
        articles[mapping["item_idx"].to_numpy()] = mapping["article_id"].to_numpy()
        return cls(
            _neighbors(matrix, articles, settings),
            mapping,
            Popularity.fit(train).global_items,
            settings,
        )

    def similar_items(self, article_id: int, k: int) -> list[tuple[int, float]]:
        """Read a single stored neighbor row in its original rank order."""
        idx = self._indices[article_id]
        start, end = self.neighbors.indptr[idx : idx + 2]
        seen = {article_id}
        result = []
        for pos in range(start, end):
            article = self._articles[self.neighbors.indices[pos]]
            if article not in seen:
                result.append((article, float(self.neighbors.data[pos])))
                seen.add(article)
                if len(result) == k:
                    break
        return result

    def scored(self, seen: Collection[int]) -> tuple[list[int], list[float]]:
        """Aggregate cosine similarities over purchased items."""
        history = set(seen)
        totals: dict[int, float] = defaultdict(float)
        for article in sorted(history):
            idx = self._indices.get(article)
            if idx is None:
                continue
            start, end = self.neighbors.indptr[idx : idx + 2]
            for neighbor, score in zip(
                self.neighbors.indices[start:end].tolist(),
                self.neighbors.data[start:end].tolist(),
                strict=True,
            ):
                candidate = self._articles[neighbor]
                if candidate not in history:
                    totals[candidate] += score
        k = self.settings.candidates_per_user
        pure = sorted(totals, key=lambda item: (-totals[item], item))[:k]
        return pure, [totals[item] for item in pure]

    def recommend(self, seen: Collection[int]) -> tuple[list[int], list[int]]:
        pure, _ = self.scored(seen)
        k = self.settings.candidates_per_user
        excluded = set(seen).union(pure)
        fill = islice((item for item in self.global_items if item not in excluded), k - len(pure))
        return pure, [*pure, *fill]

    def save(self, directory: Path) -> None:
        directory.mkdir()
        save_npz(directory / "neighbors.npz", self.neighbors)
        self.mapping.write_parquet(directory / "item_mapping.parquet")
        metadata = {"settings": asdict(self.settings), "global_items": self.global_items}
        (directory / "model.json").write_text(json.dumps(metadata), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> ItemToItem:
        metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        return cls(
            load_npz(directory / "neighbors.npz"),
            pl.read_parquet(directory / "item_mapping.parquet"),
            metadata["global_items"],
            ItemSettings(**metadata["settings"]),
        )
