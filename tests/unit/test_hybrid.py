from pathlib import Path

import polars as pl
import pytest

from hm_recsys.config import load_config
from hm_recsys.models.hybrid import EXPERIMENTS, SOURCES, fuse, overlap


def pool() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "user_idx": [0] * 5 + [1],
            "item_idx": [1, 2, 3, 4, 5, 1],
            "als_rank": [2, 1, None, None, None, None],
            "item_to_item_rank": [1, None, 2, None, None, None],
            "recent_popularity_rank": [None, None, None, 1, None, None],
            "global_popularity_rank": [None, None, None, 2, 1, 1],
            "als_score": [0.2, 0.3, None, None, None, None],
            "item_to_item_score": [0.9, None, 0.4, None, None, None],
        }
    ).lazy()


def test_weighted_rrf_fallback_and_inactive_sources() -> None:
    settings = load_config("configs/base.yaml")["hybrid"]
    result = fuse(pool(), EXPERIMENTS["B"], settings).collect()
    user = result.filter(pl.col("user_idx") == 0)
    assert user["item_idx"].to_list() == [1, 2, 3, 5, 4]
    assert user["rrf_score"][0] == pytest.approx(1 / 61 + 1 / 62)
    assert user["source_count"].to_list() == [2, 1, 1, 0, 0]
    assert user["als_score"][2] is None and user["als_rank"][2] is None
    assert user["is_recent_popularity"].sum() == 0
    cold = result.filter(pl.col("user_idx") == 1)
    assert cold["is_fallback"].item() and cold["rrf_score"].item() == 0
    settings["weights"]["item_to_item"] = 2
    settings["candidate_k"] = 2
    weighted = fuse(pool(), EXPERIMENTS["B"], settings).collect()
    assert weighted["rrf_score"][0] == pytest.approx(2 / 61 + 1 / 62)
    assert weighted["item_idx"].to_list() == [1, 3, 1]
    assert weighted.equals(
        fuse(pool().sort("item_idx", descending=True), EXPERIMENTS["B"], settings).collect()
    )


def test_overlap_and_no_label_injection() -> None:
    positives = pl.DataFrame({"user_idx": [0, 0], "item_idx": [3, 99]}).lazy()
    df = overlap(pool(), positives)
    pair = df.filter((pl.col("source_a") == SOURCES[0]) & (pl.col("source_b") == SOURCES[1]))
    assert pair["jaccard"].item() == pytest.approx(1 / 6)
    assert pair["positive_only_b"].item() == 1
    assert pair["only_a"].item() == 0.5
    cfg = load_config(Path("configs/base.yaml"))["hybrid"]
    result = fuse(pool(), EXPERIMENTS["A"], cfg).collect()
    assert (
        99 not in result["item_idx"]
        and not result.select("user_idx", "item_idx").is_duplicated().any()
    )


def test_budget_and_article_tie_breaker() -> None:
    settings = load_config("configs/base.yaml")["hybrid"]
    large = pl.DataFrame(
        {
            "user_idx": [0] * 200,
            "item_idx": list(range(200)),
            "als_rank": [*range(1, 101), *[None] * 100],
            "item_to_item_rank": [*[None] * 100, *range(1, 101)],
            "global_popularity_rank": [None] * 200,
            "recent_popularity_rank": [None] * 200,
            "als_score": [None] * 200,
            "item_to_item_score": [None] * 200,
        }
    )
    result = fuse(large.lazy(), EXPERIMENTS["B"], settings).collect()
    assert result.height == 100 and result["hybrid_rank"].to_list() == list(range(1, 101))
    assert result["item_idx"].head(4).to_list() == [0, 100, 1, 101]
    assert result["item_idx"].n_unique() == 100


def test_cutoff_and_cache_identity(tmp_path: Path) -> None:
    from datetime import date

    from hm_recsys.pipelines.hybrid import checked_cache, write_sources
    from hm_recsys.pipelines.item_to_item import train_digest
    from hm_recsys.pipelines.ranker_data import write_json

    cfg = load_config("configs/base.yaml")
    cutoff = date(2020, 8, 12)
    with pytest.raises(ValueError, match="cutoff"):
        write_sources(
            pl.DataFrame({"t_dat": [cutoff]}).lazy(), pl.DataFrame(), cutoff, cfg, tmp_path
        )
    folder = tmp_path / "train"
    folder.mkdir()
    path = folder / "sources.parquet"
    pool().collect().write_parquet(path)
    identity = dict(period="train", cutoff=str(cutoff), source_sha256=train_digest(path), seed=42)
    write_json(folder / "cache.json", identity)
    assert checked_cache(folder, identity).collect().equals(pool().collect())
    for changed in [dict(period="validation"), dict(seed=1), dict(cutoff="2020-08-26")]:
        with pytest.raises(ValueError, match="cache"):
            checked_cache(folder, {**identity, **changed})
    pool().head(1).collect().write_parquet(path)
    with pytest.raises(ValueError, match="cache"):
        checked_cache(folder, identity)


def test_pure_cache_seen_cold_and_als_baseline(tmp_path: Path) -> None:
    from datetime import date

    from hm_recsys.models.als import ALSModel, ALSSettings
    from hm_recsys.pipelines.hybrid import write_sources

    cfg = load_config("configs/data_small_temporal.yaml")
    cfg["als"].update(factors=2, iterations=2)
    cfg["resources"]["threads"] = 1
    history = pl.DataFrame(
        {
            "user_idx": [0, 0, 1, 1],
            "customer_id": ["a", "a", "b", "b"],
            "item_idx": [0, 1, 1, 2],
            "article_id": [11, 12, 12, 13],
            "t_dat": [date(2020, 8, 10)] * 4,
        }
    ).lazy()
    users = pl.DataFrame({"user_idx": [0, 2], "customer_id": ["a", "c"], "seen": [[11, 12], []]})
    write_sources(history, users, date(2020, 8, 12), cfg, tmp_path)
    cache = pl.read_parquet(tmp_path / "sources.parquet")
    assert cache.filter(pl.col("user_idx") == 0)["item_idx"].to_list() == [2]
    cold = cache.filter(pl.col("user_idx") == 2)
    assert cold["als_rank"].null_count() == cold.height == cold["item_to_item_rank"].null_count()
    model = ALSModel.fit(history, ALSSettings(**cfg["als"], random_state=42, num_threads=1))
    ranked = fuse(cache.lazy(), EXPERIMENTS["A"], cfg["hybrid"]).collect()
    for user, customer, _ in users.iter_rows():
        pure, _, fill = model.recommend(customer)
        ids = ranked.filter(pl.col("user_idx") == user)["item_idx"].to_list()
        assert [11 + i for i in ids] == pure + fill
    assert ranked.filter(pl.col("user_idx") == 2)["is_fallback"].all()
