from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from hm_recsys.pipelines.final_evaluation import (
    FAILURE_BUCKETS,
    _benchmark_latency_and_determinism,
    _EvalState,
    _evaluate_user,
    classify_test_pairs,
    paired_bootstrap_ci,
    verify_temporal_integrity,
)
from hm_recsys.serving import ModelBundle
from hm_recsys.utils.artifacts import train_digest


def test_failure_analysis_mutually_exclusive_partition() -> None:
    pairs = {
        ("u1", 10),  # hit top 10
        ("u1", 11),  # in candidates, missed by ranker
        ("u1", 12),  # in candidates, dropped by reranking
        ("u1", 13),  # already purchased seen
        ("u1", 14),  # out of catalog historical item
        ("u1", 15),  # new item unseen before cutoff
        ("u2", 20),  # cold user missed in candidates
        ("u1", 21),  # eligible known user missed in candidates
    }
    res = classify_test_pairs(
        pairs,
        final_top_10_by_user={"u1": {10}},
        lgbm_top_10_by_user={"u1": {10, 12}},
        candidates_by_user={"u1": {10, 11, 12}},
        seen_by_user={"u1": {13}},
        cold_users={"u2"},
        catalog_items={10, 11, 12, 13, 20, 21},
        historical_all_articles={10, 11, 12, 13, 14, 20, 21},
    )
    assert res["total_distinct_pairs"] == len(pairs)
    assert sum(res[b] for b in FAILURE_BUCKETS) == len(pairs)
    assert res["hit_top_10"] == 1
    assert res["in_candidates_missed_top_10"] == 2
    assert res["missed_by_ranker"] == 1
    assert res["dropped_by_reranking"] == 1
    assert res["already_purchased_seen"] == 1
    assert res["out_of_catalog_historical_item"] == 1
    assert res["new_item_unseen_before_cutoff"] == 1
    assert res["cold_user_missed_in_candidates"] == 1
    assert res["eligible_known_user_missed_in_candidates"] == 1


def test_paired_bootstrap_ci_deterministic_and_bounds() -> None:
    base = np.array([0.0, 0.1, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0], dtype=np.float64)
    cand = np.array([0.2, 0.3, 0.1, 0.2, 0.1, 0.0, 0.3, 0.1], dtype=np.float64)
    a = paired_bootstrap_ci(base, cand, n_resamples=500, seed=42)
    b = paired_bootstrap_ci(base, cand, n_resamples=500, seed=42)
    assert a == b
    assert a["ci_low"] <= a["abs_diff"] <= a["ci_high"]  # type: ignore[operator]
    assert a["discordant_users"] == 6
    assert a["excludes_zero"] is True


def test_temporal_leakage_guard_rejects_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hm_recsys.pipelines.final_evaluation as fe

    manifests = tmp_path / "manifests"
    silver = tmp_path / "silver/demo"
    splits = tmp_path / "gold/demo/splits"
    for d in (manifests, silver, splits):
        d.mkdir(parents=True)
    articles = silver / "articles.parquet"
    pl.DataFrame({"article_id": [1]}).write_parquet(articles)
    (splits / "snapshot_id").write_text("demo-1")

    import json

    (manifests / "demo_snapshot.json").write_text(
        json.dumps(
            {
                "snapshot_id": "demo-1",
                "split_dates": {"max_date": "2020-09-22"},
                "sha256": {"articles.parquet": train_digest(articles)},
                "counts": {"items": 1},
            }
        )
    )
    # Invalid overlapping boundaries: test_start <= validation_start
    (manifests / "demo_temporal_split.json").write_text(
        json.dumps(
            {
                "snapshot_id": "demo-1",
                "boundaries": {
                    "label_start": "2020-08-12",
                    "validation_start": "2020-08-26",
                    "test_start": "2020-08-20",
                },
                "splits": {},
                "leakage_checks": {},
            }
        )
    )
    monkeypatch.setattr(fe, "PROJECT_ROOT", tmp_path)
    cfg: dict[str, Any] = {
        "sample": {"name": "demo"},
        "paths": {
            "manifest_dir": "manifests",
            "silver_dir": "silver",
            "gold_dir": "gold",
        },
    }
    with pytest.raises(ValueError, match="Invalid split ordering"):
        verify_temporal_integrity(cfg)


def test_synthetic_bundle_final_evaluation_invariants(exported: Path) -> None:
    bundle = ModelBundle.load(exported)
    state = _EvalState(
        als=bundle.als,
        neighbors=bundle.neighbors,
        recent=bundle.recent,
        global_items=bundle.als.global_items,
        users=bundle.users,
        catalog=bundle.catalog,
        user_rows=bundle.user_rows,
        item_indices=bundle.item_indices,
        ranker_extended=bundle.ranker,
        ranker_e13=None,
        selected_experiment=str(bundle.manifest["source_experiment"]),
        hybrid_cfg=bundle.manifest["hybrid"],
        reranking_cfg=bundle.manifest["reranking"],
        cutoff=date.fromisoformat(bundle.manifest["feature_cutoff"]),
        model_version=str(bundle.manifest["model_version"]),
        manifest=bundle.manifest,
    )
    catalog_items = set(bundle.catalog["article_id"].to_list())
    seen_out: set[int] = set()
    rows, fail_info = _evaluate_user(state, "0", {101, 102}, catalog_items, "6-20", seen_out)
    assert rows
    for r in rows:
        assert r["duplicate_rate"] == 0.0
        assert r["seen_rate"] == 0.0
        assert r["candidate_count"] <= 100
        assert len(r["top_10"]) <= 10
        if r["model"].endswith("_reranked"):
            assert r["product_violation_rate"] == 0.0
            assert r["category_violation_rate"] == 0.0
    assert not fail_info["cold"]
    assert len(fail_info["lgbm_top_10"]) <= 10
    assert len(fail_info["final_top_10"]) <= 10

    eff = _benchmark_latency_and_determinism(state, ["0", "cold-user-1"])
    assert eff["deterministic"] is True
    assert eff["users_measured"] == 2
