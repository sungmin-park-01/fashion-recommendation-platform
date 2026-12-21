from datetime import date
from math import sqrt
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.sparse import isspmatrix_csr

from hm_recsys.models.item_to_item import ItemSettings, ItemToItem, binary_interactions


def _train(rows: list[tuple[int, int, int]]) -> pl.LazyFrame:
    return (
        pl.DataFrame(rows, schema=["user_idx", "item_idx", "article_id"], orient="row")
        .with_columns(pl.lit(date(2020, 1, 1)).alias("t_dat"))
        .lazy()
    )


def test_binary_cosine_and_round_trip(tmp_path: Path) -> None:
    # Item IDs deliberately differ from index order. Index 2 is absent from train.
    rows = [(0, 0, 30), (0, 0, 30), (0, 1, 20), (0, 3, 10), (2, 1, 20), (3, 4, 40)]
    train = _train(rows)
    matrix = binary_interactions(train)
    assert isspmatrix_csr(matrix)
    assert matrix.dtype == np.float32
    assert matrix.nnz == 5
    assert matrix[0, 0] == 1
    settings = ItemSettings(50, 100, 2)
    model = ItemToItem.fit(train, settings)
    graph = model.neighbors
    assert isspmatrix_csr(graph)
    assert graph.nnz == 6
    assert graph[0, 1] == pytest.approx(1 / sqrt(2))
    assert graph[0, 3] == pytest.approx(1)
    assert graph[1, 3] == pytest.approx(1 / sqrt(2))
    assert not graph.diagonal().any()
    assert np.all(graph.data > 0)
    assert model.recommend([30, 20, 30]) == ([10], [10, 40])
    assert model.recommend([]) == ([], [20, 30, 10, 40])
    assert model.recommend([40]) == ([], [20, 30, 10])

    model.save(tmp_path / "model")
    loaded = ItemToItem.load(tmp_path / "model")
    shuffled = ItemToItem.fit(_train(rows[::-1]), ItemSettings(50, 100, 500))
    assert loaded.settings == settings
    for other in (loaded, shuffled):
        assert (graph != other.neighbors).nnz == 0
        for seen in ([], [20], [10, 20], [30, 40], [999]):
            assert model.recommend(seen) == other.recommend(seen)


def test_similarity_sums_precede_single_hits() -> None:
    # 40 shares both seeds. 10 only shares 20 and wins a single-score tie by ID.
    train = _train([(0, 0, 20), (0, 1, 10), (0, 2, 40), (1, 2, 40), (1, 3, 30), (2, 1, 10)])
    model = ItemToItem.fit(train, ItemSettings(50, 100, 1))
    assert model.recommend([20, 30])[0] == [40, 10]


def test_limits_and_article_id_tie_break() -> None:
    # Each seed has 54 tied neighbors from its own basket.
    rows = [(idx // 55, idx, 1000 - idx) for idx in range(165)]
    model = ItemToItem.fit(_train(rows), ItemSettings(50, 100, 16))
    assert np.all(np.diff(model.neighbors.indptr) == 50)
    assert model.recommend([1000])[0] == list(range(946, 996))
    history = [1000, 945, 890]
    pure, filled = model.recommend(history)
    assert pure == filled == sorted(set(pure))
    assert len(pure) == 100
    assert not set(pure).intersection(history)
    assert len(model.recommend([])[1]) == 100


def test_singleton_catalog() -> None:
    model = ItemToItem.fit(_train([(20, 0, 80)]), ItemSettings(50, 100, 128))
    assert model.neighbors.nnz == 0
    assert model.recommend([80]) == ([], [])
    assert model.recommend([]) == ([], [80])
