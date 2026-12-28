from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares  # type: ignore[import-untyped]
from implicit.cpu.als import AlternatingLeastSquares as CPUModel  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix, load_npz, save_npz  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from hm_recsys.models.item_to_item import binary_interactions
from hm_recsys.models.popularity import Popularity
from hm_recsys.utils.artifacts import check_model_snapshot, train_digest


@dataclass(frozen=True)
class ALSSettings:
    factors: int
    regularization: float
    alpha: float
    iterations: int
    candidate_k: int
    random_state: int
    num_threads: int

    def __post_init__(self) -> None:
        if (
            min(self.factors, self.iterations, self.num_threads) < 1
            or not 1 <= self.candidate_k <= 100
        ):
            raise ValueError("Expected positive ALS dimensions and candidate_k between 1 and 100.")
        if self.alpha <= 0 or self.regularization <= 0:
            raise ValueError("Expected positive ALS confidence and regularization.")


@dataclass
class ALSModel:
    solver: CPUModel
    matrix: csr_matrix
    users: pl.DataFrame
    items: pl.DataFrame
    global_items: list[int]
    settings: ALSSettings

    def __post_init__(self) -> None:
        self.user_indices = dict(self.users.select("customer_id", "user_idx").iter_rows())
        self.indices = self.items["item_idx"].to_numpy()
        self.articles = self.items["article_id"].to_numpy()
        self.article_by_idx = dict(self.items.select("item_idx", "article_id").iter_rows())

    @classmethod
    def fit(cls, train: pl.LazyFrame, settings: ALSSettings) -> ALSModel:
        # Estimate sparse workspaces and factor copies before allocating by mapped index.
        users_max, items_max, rows = (
            train.select(pl.col("user_idx").max(), pl.col("item_idx").max(), pl.len())
            .collect()
            .row(0)
        )
        if rows == 0:
            raise ValueError("Train split is empty.")
        dimension = users_max + items_max + 2
        estimate = 512_000_000 + 128 * rows + dimension * (16 * settings.factors + 128)
        if estimate >= 10_000_000_000:
            raise MemoryError("Estimated ALS working memory exceeds 10 GB.")
        matrix = binary_interactions(train)
        users = train.select("user_idx", "customer_id").unique().sort("user_idx").collect()
        items = train.select("item_idx", "article_id").unique().sort("article_id").collect()
        with threadpool_limits(limits=1, user_api="blas"):
            solver = AlternatingLeastSquares(
                factors=settings.factors,
                regularization=settings.regularization,
                alpha=settings.alpha,
                iterations=settings.iterations,
                random_state=settings.random_state,
                num_threads=settings.num_threads,
                use_gpu=False,
                dtype=np.float32,
            )
            solver.fit(matrix, show_progress=False)
        return cls(solver, matrix, users, items, Popularity.fit(train).global_items, settings)

    def recommend(self, customer: str) -> tuple[list[int], list[float], list[int]]:
        """Return scored ALS items and a separate unscored popularity suffix."""
        user = self.user_indices.get(customer)
        pure: list[int] = []
        scores: list[float] = []
        excluded: set[int] = set()
        k = self.settings.candidate_k
        if user is not None:
            start, end = self.matrix.indptr[user : user + 2]
            seen = self.matrix.indices[start:end]
            # Only one user's score vector is materialized.
            raw = np.einsum("ij,j->i", self.solver.item_factors, self.solver.user_factors[user])
            raw[seen] = -np.inf
            valid = raw[self.indices]
            positions = np.flatnonzero(np.isfinite(valid))
            if len(positions) > k:
                cutoff = np.partition(valid[positions], -k)[-k]
                positions = positions[valid[positions] >= cutoff]
            order = np.lexsort((self.articles[positions], -valid[positions]))
            top = positions[order[:k]]
            pure = self.articles[top].tolist()
            scores = valid[top].tolist()
            if len(pure) == k:
                return pure, scores, []
            excluded.update(self.article_by_idx[i] for i in seen)
            excluded.update(pure)
        fill = list(islice((i for i in self.global_items if i not in excluded), k - len(pure)))
        return pure, scores, fill

    def save(self, directory: Path, digest: str) -> None:
        directory.mkdir()
        self.solver.save(str(directory / "als.npz"))
        save_npz(directory / "interactions.npz", self.matrix)
        self.users.write_parquet(directory / "users.parquet")
        self.items.write_parquet(directory / "items.parquet")
        metadata = {"settings": asdict(self.settings), "global_items": self.global_items}
        (directory / "model.json").write_text(json.dumps(metadata))
        (directory / "train.sha256").write_text(digest)

    @classmethod
    def load_serving(
        cls,
        directory: Path,
        users: pl.DataFrame,
        items: pl.DataFrame,
        global_items: list[int],
        settings: ALSSettings,
    ) -> ALSModel:
        return cls(
            CPUModel.load(str(directory / "als.npz")),
            load_npz(directory / "interactions.npz"),
            users,
            items,
            global_items,
            settings,
        )

    @classmethod
    def load(cls, directory: Path, train_path: Path) -> ALSModel:
        check_model_snapshot(train_path, directory)
        if (directory / "train.sha256").read_text() != train_digest(train_path):
            raise ValueError("Model was trained on a different train split.")
        meta = json.loads((directory / "model.json").read_text())
        return cls.load_serving(
            directory,
            pl.read_parquet(directory / "users.parquet"),
            pl.read_parquet(directory / "items.parquet"),
            meta["global_items"],
            ALSSettings(**meta["settings"]),
        )
