"""Held-out test evaluation protocol for H&M recommendation models (Stage 15.1).

Supports two strictly separated protocols without ever tuning on or training with
``test.parquet``:

- ``frozen_serving_bundle`` (primary): evaluates the pinned Stage 11 serving bundle
  (cutoff ``2020-08-26``) directly against held-out ``test.parquet`` (``2020-09-09..2020-09-22``).
- ``pre_test_refreshed`` (secondary sensitivity): refreshes retrieval models and
  feature tables on ``train + ranker_label + validation`` (``< 2020-09-09``) using
  the frozen Stage 10.2 hyperparameters, frozen train catalog, and frozen LightGBM
  booster (no retraining or early stopping on test).
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from numpy.typing import NDArray

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.evaluation.metrics import USER_METRICS, eligible_metrics, score_user, summarize
from hm_recsys.features.ranking import FEATURES, request_features
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.models.hybrid import EXPERIMENTS, POOL_SCHEMA, fuse, pool_rows
from hm_recsys.models.item_to_item import ItemSettings, ItemToItem
from hm_recsys.models.popularity import Popularity
from hm_recsys.models.ranker import load_booster, matrix, ordered_scores, select_positions
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.evaluate import _segment
from hm_recsys.pipelines.ranker_data import read_json, validate_period, write_json
from hm_recsys.pipelines.ranker_evaluation import EXTRA, list_metrics
from hm_recsys.pipelines.ranking import feature_tables
from hm_recsys.serving import ModelBundle, Recommender
from hm_recsys.serving.bundle import EXTENDED
from hm_recsys.tracking.mlflow import (
    _load_mlflow,
    finish_run,
    git_metadata,
    record_failure_to_run,
    resolve_mlflow_settings,
    validate_artifact_safety,
)
from hm_recsys.utils.artifacts import snapshot_id as read_snapshot_id
from hm_recsys.utils.artifacts import train_digest

PROTOCOLS = frozenset({"frozen_serving_bundle", "pre_test_refreshed"})
DEFAULT_MLFLOW_EXPERIMENT = "hm-recsys-final-evaluation"

FAILURE_BUCKETS = (
    "hit_top_10",
    "in_candidates_missed_top_10",
    "already_purchased_seen",
    "out_of_catalog_historical_item",
    "new_item_unseen_before_cutoff",
    "cold_user_missed_in_candidates",
    "eligible_known_user_missed_in_candidates",
)


@dataclass
class _EvalState:
    als: ALSModel
    neighbors: ItemToItem
    recent: list[int]
    global_items: list[int]
    users: pl.DataFrame
    catalog: pl.DataFrame
    user_rows: dict[str, int]
    item_indices: dict[int, int]
    ranker_extended: lgb.Booster
    ranker_e13: lgb.Booster | None
    selected_experiment: str
    hybrid_cfg: dict[str, Any]
    reranking_cfg: dict[str, Any]
    cutoff: date
    model_version: str
    manifest: dict[str, Any]


def verify_temporal_integrity(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate snapshot identity, catalog digest, and strict non-overlapping splits."""
    name = str(cfg["sample"]["name"])
    paths = cfg["paths"]
    manifests = PROJECT_ROOT / paths["manifest_dir"]
    silver = PROJECT_ROOT / paths["silver_dir"] / name
    splits = PROJECT_ROOT / paths["gold_dir"] / name / "splits"

    snap = read_json(manifests / f"{name}_snapshot.json")
    split = read_json(manifests / f"{name}_temporal_split.json")
    disk_snap_id = read_snapshot_id(splits)
    if (
        disk_snap_id is None
        or disk_snap_id != snap["snapshot_id"]
        or split["snapshot_id"] != snap["snapshot_id"]
    ):
        raise ValueError("Snapshot ID mismatch between splits and manifests.")
    if train_digest(silver / "articles.parquet") != snap["sha256"]["articles.parquet"]:
        raise ValueError("Articles catalog checksum mismatch.")

    boundaries = split["boundaries"]
    label_start = date.fromisoformat(boundaries["label_start"])
    val_start = date.fromisoformat(boundaries["validation_start"])
    test_start = date.fromisoformat(boundaries["test_start"])
    end_date = date.fromisoformat(snap["split_dates"]["max_date"])
    if not (label_start < val_start < test_start <= end_date):
        raise ValueError(
            f"Invalid split ordering: {label_start}, {val_start}, {test_start}, {end_date}"
        )

    checks = [
        ("train", None, label_start),
        ("ranker_label", label_start, val_start),
        ("validation", val_start, test_start),
        ("test", test_start, end_date + timedelta(days=1)),
    ]
    split_stats: dict[str, Any] = {}
    for key, lo, hi in checks:
        path = splits / f"{key}.parquet"
        frame = pl.scan_parquet(path)
        validate_period(frame, lo, hi, split["splits"][key]["rows"])
        stats = (
            frame.select(
                pl.len().alias("rows"),
                pl.col("customer_id").n_unique().alias("users"),
                pl.col("article_id").n_unique().alias("items"),
                pl.col("t_dat").min().alias("min_date"),
                pl.col("t_dat").max().alias("max_date"),
            )
            .collect()
            .row(0, named=True)
        )
        split_stats[key] = {
            "rows": int(stats["rows"]),
            "users": int(stats["users"]),
            "items": int(stats["items"]),
            "min_date": str(stats["min_date"]),
            "max_date": str(stats["max_date"]),
            "sha256": train_digest(path),
        }

    return {
        "snapshot_id": disk_snap_id,
        "dataset_name": name,
        "boundaries": boundaries,
        "end_date": str(end_date),
        "splits": split_stats,
        "catalog_items": int(snap["counts"]["items"]),
        "leakage_checks": split["leakage_checks"],
    }


def classify_test_pairs(
    pairs: set[tuple[str, int]],
    *,
    final_top_10_by_user: dict[str, set[int]],
    lgbm_top_10_by_user: dict[str, set[int]],
    candidates_by_user: dict[str, set[int]],
    seen_by_user: dict[str, set[int]],
    cold_users: set[str],
    catalog_items: set[int],
    historical_all_articles: set[int],
) -> dict[str, int]:
    """Partition distinct (customer_id, article_id) test pairs into disjoint failure buckets."""
    counts = dict.fromkeys(FAILURE_BUCKETS, 0)
    missed_by_ranker = 0
    dropped_by_reranking = 0
    for user, article in pairs:
        if article in final_top_10_by_user.get(user, ()):
            counts["hit_top_10"] += 1
        elif article in candidates_by_user.get(user, ()):
            counts["in_candidates_missed_top_10"] += 1
            if article in lgbm_top_10_by_user.get(user, ()):
                dropped_by_reranking += 1
            else:
                missed_by_ranker += 1
        elif article in seen_by_user.get(user, ()):
            counts["already_purchased_seen"] += 1
        elif article not in catalog_items:
            if article in historical_all_articles:
                counts["out_of_catalog_historical_item"] += 1
            else:
                counts["new_item_unseen_before_cutoff"] += 1
        elif user in cold_users:
            counts["cold_user_missed_in_candidates"] += 1
        else:
            counts["eligible_known_user_missed_in_candidates"] += 1

    total = sum(counts.values())
    if total != len(pairs):
        raise ValueError(f"Failure partition mismatch: {total} != {len(pairs)}")
    return {
        "total_distinct_pairs": len(pairs),
        **counts,
        "missed_by_ranker": missed_by_ranker,
        "dropped_by_reranking": dropped_by_reranking,
    }


def paired_bootstrap_ci(
    baseline_scores: NDArray[np.float64],
    candidate_scores: NDArray[np.float64],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | bool | None]:
    """Compute a paired bootstrap confidence interval for candidate - baseline mean score."""
    if baseline_scores.shape != candidate_scores.shape or baseline_scores.ndim != 1:
        raise ValueError("Expected aligned 1D score arrays.")
    n = int(baseline_scores.shape[0])
    if n < 1:
        raise ValueError("Need at least one user for bootstrap CI.")
    diffs = candidate_scores - baseline_scores
    base_mean = float(np.mean(baseline_scores))
    cand_mean = float(np.mean(candidate_scores))
    abs_diff = float(np.mean(diffs))
    rel_diff_pct = (abs_diff / base_mean * 100.0) if base_mean > 0 else None

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 200
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        boot_means[start : start + size] = np.mean(diffs[idx], axis=1)

    low_q = alpha / 2.0 * 100.0
    high_q = (1.0 - alpha / 2.0) * 100.0
    ci_low = float(np.percentile(boot_means, low_q))
    ci_high = float(np.percentile(boot_means, high_q))
    excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)
    return {
        "n_users": n,
        "discordant_users": int(np.count_nonzero(diffs)),
        "baseline_mean": base_mean,
        "candidate_mean": cand_mean,
        "abs_diff": abs_diff,
        "rel_diff_pct": rel_diff_pct,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "excludes_zero": excludes_zero,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def _build_eval_state(cfg: dict[str, Any], protocol: str, integrity: dict[str, Any]) -> _EvalState:
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unsupported protocol: {protocol}")
    name = str(cfg["sample"]["name"])
    paths = cfg["paths"]
    artifacts = PROJECT_ROOT / paths["artifact_dir"]
    run_id = str(cfg["serving"]["source_run_id"])
    bundle_dir = artifacts / "model_bundle" / name / f"v1-{run_id}"
    bundle = ModelBundle.load(bundle_dir)
    manifest = bundle.manifest

    # Optional 13-feature E model on Small so both B Extended and E 13-feature are reported.
    ranker_e13: lgb.Booster | None = None
    if manifest["source_experiment"] != "E":
        e_model = artifacts / name / "hybrid" / run_id / "E/model.txt"
        if e_model.exists():
            ranker_e13 = load_booster(e_model, FEATURES)

    if protocol == "frozen_serving_bundle":
        return _EvalState(
            als=bundle.als,
            neighbors=bundle.neighbors,
            recent=bundle.recent,
            global_items=bundle.als.global_items,
            users=bundle.users,
            catalog=bundle.catalog,
            user_rows=bundle.user_rows,
            item_indices=bundle.item_indices,
            ranker_extended=bundle.ranker,
            ranker_e13=ranker_e13,
            selected_experiment=str(manifest["source_experiment"]),
            hybrid_cfg=manifest["hybrid"],
            reranking_cfg=manifest["reranking"],
            cutoff=date.fromisoformat(manifest["feature_cutoff"]),
            model_version=str(manifest["model_version"]),
            manifest=manifest,
        )

    # Secondary sensitivity protocol: refresh retrieval and feature tables strictly < test_start.
    splits = PROJECT_ROOT / paths["gold_dir"] / name / "splits"
    silver = PROJECT_ROOT / paths["silver_dir"] / name
    cutoff = date.fromisoformat(integrity["boundaries"]["test_start"])
    history = pl.concat(
        [
            pl.scan_parquet(splits / "train.parquet"),
            pl.scan_parquet(splits / "ranker_label.parquet"),
            pl.scan_parquet(splits / "validation.parquet"),
        ]
    )
    if history.filter((pl.col("t_dat") >= cutoff).fill_null(True)).limit(1).collect().height:
        raise ValueError("Refreshed history crosses test_start cutoff.")
    mapped = history.filter(pl.col("item_idx").is_not_null())
    catalog_base = pl.read_parquet(
        silver / "articles.parquet",
        columns=["item_idx", "article_id", "product_code", "product_type_no"],
    ).sort("item_idx")
    als = ALSModel.fit(mapped, ALSSettings(**manifest["als_settings"]))
    neighbors = ItemToItem.fit(mapped, ItemSettings(**manifest["item_settings"]))
    items_check = catalog_base.select("item_idx", "article_id")
    if not items_check.equals(als.items) or not items_check.equals(neighbors.mapping):
        raise ValueError("Refreshed ALS, neighbor, and frozen catalog mappings disagree.")
    recent_history = mapped.filter(pl.col("t_dat") >= cutoff - timedelta(days=28))
    recent = (
        Popularity.fit(recent_history).global_items
        if recent_history.limit(1).collect().height
        else []
    )
    users_lf, item_feat_lf = feature_tables(
        history, catalog_base.lazy().select("article_id", "product_type_no"), cutoff, [7, 28]
    )
    users = (
        users_lf.join(
            history.select("user_idx", "customer_id").unique(), on="user_idx", validate="1:1"
        )
        .join(
            als.users.lazy().select("user_idx").with_columns(pl.lit(True).alias("in_als")),
            on="user_idx",
            how="left",
        )
        .with_columns(pl.col("in_als").fill_null(False))
        .sort("user_idx")
        .collect()
    )
    catalog = (
        catalog_base.lazy()
        .join(
            item_feat_lf.filter(pl.col("item_idx").is_not_null()).drop("product_type_no"),
            on="item_idx",
            validate="1:1",
        )
        .sort("item_idx")
        .collect()
    )
    user_rows = {u: i for i, u in enumerate(users["customer_id"])}
    item_indices = dict(catalog.select("article_id", "item_idx").iter_rows())
    return _EvalState(
        als=als,
        neighbors=neighbors,
        recent=recent,
        global_items=als.global_items,
        users=users,
        catalog=catalog,
        user_rows=user_rows,
        item_indices=item_indices,
        ranker_extended=bundle.ranker,
        ranker_e13=ranker_e13,
        selected_experiment=str(manifest["source_experiment"]),
        hybrid_cfg=manifest["hybrid"],
        reranking_cfg=manifest["reranking"],
        cutoff=cutoff,
        model_version=f"{manifest['model_version']}+refreshed-{cutoff}",
        manifest=manifest,
    )


def _rank_candidates(
    state: _EvalState,
    candidates: pl.DataFrame,
    customer_id: str,
    booster: lgb.Booster,
    features: dict[str, type[pl.DataType]],
    *,
    legacy_rank: bool = False,
) -> tuple[pl.DataFrame, list[int]]:
    row = state.user_rows.get(customer_id)
    user = state.users.slice(row, 1) if row is not None else state.users.head(0)
    metadata = state.catalog[candidates["item_idx"].to_list()]
    user_values = user.row(0, named=True) if user.height else {}
    columns = [name for name in user.columns if name not in ("user_idx", "customer_id", "in_als")]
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
    if legacy_rank:
        data = data.with_columns(pl.col("hybrid_rank").alias("als_rank"))
    data = data.with_columns(pl.col(k).cast(dtype) for k, dtype in FEATURES.items())
    x = matrix(data.select(list(features)), features)
    ranked = ordered_scores(data, np.asarray(booster.predict(x, num_threads=1)))
    return ranked, []


def _evaluate_user(
    state: _EvalState,
    customer_id: str,
    relevant: set[int],
    catalog_items: set[int],
    segment: str,
    seen_out: set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    k = int(state.hybrid_cfg["source_k"])
    rules = state.reranking_cfg
    row = state.user_rows.get(customer_id)
    user_idx = int(state.users.item(row, "user_idx")) if row is not None else -1

    seen: set[int] = set()
    if customer_id in state.als.user_indices:
        start, end = state.als.matrix.indptr[user_idx : user_idx + 2]
        seen = {state.als.article_by_idx[i] for i in state.als.matrix.indices[start:end]}
    seen_out.update(seen)

    pure_als, als_scores, als_fill = state.als.recommend(customer_id)
    item_pure, item_sims = state.neighbors.scored(seen)
    item_fill = list(
        islice(
            (i for i in state.global_items if i not in seen and i not in item_pure),
            k - len(item_pure),
        )
    )
    recent_list = list(islice((i for i in state.recent if i not in seen), k))
    global_list = list(islice((i for i in state.global_items if i not in seen), k))

    rows = pool_rows(
        user_idx,
        pure_als,
        als_scores,
        item_pure,
        item_sims,
        recent_list,
        global_list,
        state.item_indices,
        seen,
        k,
    )
    pool_lf = pl.DataFrame(rows, schema=POOL_SCHEMA, orient="row").lazy()

    catalog_lookup = state.catalog.select("article_id", "product_code", rules["category_column"])
    prod_map = dict(catalog_lookup.select("article_id", "product_code").iter_rows())
    cat_map = dict(catalog_lookup.select("article_id", rules["category_column"]).iter_rows())

    model_lists: dict[str, list[int]] = {
        "global_popularity": global_list[:k],
        "recent_popularity": recent_list[:k],
        "item_to_item": (item_pure + item_fill)[:k],
        "als": (pure_als + als_fill)[:k],
    }

    hybrid_candidates: dict[str, pl.DataFrame] = {}
    for exp_key in ("C", "E") if state.selected_experiment == "E" else ("B", "C", "E"):
        cand_df = fuse(pool_lf, EXPERIMENTS[exp_key], state.hybrid_cfg).collect()
        hybrid_candidates[exp_key] = cand_df
        model_lists[f"hybrid_{exp_key.lower()}"] = [
            state.als.article_by_idx[int(i)] for i in cand_df["item_idx"].to_list()[:k]
        ]

    sel = state.selected_experiment
    sel_lower = sel.lower()
    ranked_sel, _ = _rank_candidates(
        state, hybrid_candidates[sel], customer_id, state.ranker_extended, EXTENDED
    )
    sel_articles = ranked_sel["article_id"].to_list()
    sel_prods = ranked_sel["product_code"].to_list()
    sel_cats = ranked_sel[rules["category_column"]].to_list()
    sel_positions = select_positions(sel_articles, sel_prods, sel_cats, seen, rules)
    model_lists[f"hybrid_{sel_lower}_lgbm"] = sel_articles[:k]
    model_lists[f"hybrid_{sel_lower}_lgbm_reranked"] = [sel_articles[i] for i in sel_positions]

    if state.ranker_e13 is not None:
        ranked_e, _ = _rank_candidates(
            state, hybrid_candidates["E"], customer_id, state.ranker_e13, FEATURES
        )
        e_articles = ranked_e["article_id"].to_list()
        e_positions = select_positions(
            e_articles,
            ranked_e["product_code"].to_list(),
            ranked_e[rules["category_column"]].to_list(),
            seen,
            rules,
        )
        model_lists["hybrid_e_lgbm"] = e_articles[:k]
        model_lists["hybrid_e_lgbm_reranked"] = [e_articles[i] for i in e_positions]

    final_name = f"hybrid_{sel_lower}_lgbm_reranked"
    lgbm_name = f"hybrid_{sel_lower}_lgbm"
    cand_name = f"hybrid_{sel_lower}"

    eligible = (relevant & catalog_items) - seen
    score_rows: list[dict[str, Any]] = []
    for model_name, ranking in model_lists.items():
        if len(ranking) > 100 or len(set(ranking)) != len(ranking):
            raise ValueError(f"Invalid candidate list for {model_name}")
        top = ranking[: rules["top_k"]]
        if len(top) > rules["top_k"]:
            raise ValueError(f"Top-k overflow for {model_name}")
        if any(item in seen for item in top):
            raise ValueError(f"Seen item leaked for {model_name}")
        # For reranked top-10 lists, Recall@100 reflects the underlying 100-item candidate pool.
        if model_name == final_name:
            pool = model_lists[cand_name]
        elif model_name == "hybrid_e_lgbm_reranked":
            pool = model_lists["hybrid_e"]
        else:
            pool = ranking
        hits = set(pool) & relevant
        metrics = score_user(ranking, relevant)
        metrics["recall_at_100"] = len(hits) / len(relevant)
        lm = list_metrics(
            top,
            [prod_map.get(a) for a in top],
            [cat_map.get(a) for a in top],
            seen,
            rules,
        )
        score_rows.append(
            {
                "model": model_name,
                "customer_id": customer_id,
                "segment": segment,
                "top_10": top,
                "candidate_count": len(pool),
                "candidate_hit": bool(hits),
                "candidate_hits": len(hits),
                "actual_pairs": len(relevant),
                "candidate_ndcg": score_user(top, hits)["ndcg_at_10"] if hits else None,
                **metrics,
                **eligible_metrics(top, hits, eligible),
                **lm,
            }
        )

    failure_inputs = {
        "final_top_10": set(model_lists[final_name][: rules["top_k"]]),
        "lgbm_top_10": set(model_lists[lgbm_name][: rules["top_k"]]),
        "candidates": set(model_lists[cand_name]),
        "cold": customer_id not in state.als.user_indices,
    }
    return score_rows, failure_inputs


def _benchmark_latency_and_determinism(
    state: _EvalState, test_users: list[str]
) -> dict[str, Any]:
    """Measure single-user Recommender inference latency and repeat-run determinism."""
    bundle_mock = ModelBundle(
        manifest=state.manifest,
        als=state.als,
        neighbors=state.neighbors,
        ranker=state.ranker_extended,
        users=state.users,
        catalog=state.catalog,
        recent=state.recent,
        user_rows=state.user_rows,
        item_indices=state.item_indices,
    )
    engine = Recommender(bundle_mock)
    for user in test_users[:20]:
        engine.recommend(user, 10)
    latencies_ms: list[float] = []
    for user in test_users:
        t0 = perf_counter()
        engine.recommend(user, 10)
        latencies_ms.append((perf_counter() - t0) * 1000.0)
    sample_users = test_users[:50]
    first = [engine.recommend(u, 10) for u in sample_users]
    second = [engine.recommend(u, 10) for u in sample_users]
    deterministic = first == second
    if not deterministic:
        raise ValueError("Repeat inference produced non-deterministic recommendations.")
    return {
        "users_measured": len(latencies_ms),
        "warmup_requests": min(20, len(test_users)),
        "mean_ms": float(np.mean(latencies_ms)),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "determinism_verified_users": len(sample_users),
        "deterministic": deterministic,
    }


def _load_validation_reference(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    name = str(cfg["sample"]["name"])
    run_id = str(cfg["serving"]["source_run_id"])
    run_dir = PROJECT_ROOT / cfg["paths"]["artifact_dir"] / name / "hybrid" / run_id
    sel = str(cfg["serving"]["experiment"]).lower()
    out: dict[str, dict[str, float]] = {}
    ext_path = run_dir / "extended/overall.csv"
    if ext_path.exists():
        ext = pl.read_csv(ext_path)
        for stage, label in [
            ("retrieval", f"hybrid_{sel}"),
            ("lightgbm", f"hybrid_{sel}_lgbm"),
            ("reranked", f"hybrid_{sel}_lgbm_reranked"),
        ]:
            row = ext.filter(pl.col("model") == stage)
            if row.height == 1:
                out[label] = {
                    m: float(row.item(0, m))
                    for m in (
                        "recall_at_100",
                        "recall_at_10",
                        "ndcg_at_10",
                        "hit_rate_at_10",
                        "coverage_at_10",
                        "diversity_at_10",
                    )
                }
    comp_path = run_dir / "ranking_comparison.csv"
    if comp_path.exists():
        comp = pl.read_csv(comp_path)
        for exp_key, model_key in [("A", "als"), ("C", "hybrid_c"), ("E", "hybrid_e")]:
            if model_key in out:
                continue
            row = comp.filter((pl.col("experiment") == exp_key) & (pl.col("model") == "retrieval"))
            if row.height == 1:
                out[model_key] = {
                    m: float(row.item(0, m))
                    for m in (
                        "recall_at_100",
                        "recall_at_10",
                        "ndcg_at_10",
                        "hit_rate_at_10",
                        "coverage_at_10",
                        "diversity_at_10",
                    )
                }
        if sel != "e":
            for stage, label in [
                ("lightgbm", "hybrid_e_lgbm"),
                ("reranked", "hybrid_e_lgbm_reranked"),
            ]:
                row = comp.filter((pl.col("experiment") == "E") & (pl.col("model") == stage))
                if row.height == 1:
                    out[label] = {
                        m: float(row.item(0, m))
                        for m in (
                            "recall_at_100",
                            "recall_at_10",
                            "ndcg_at_10",
                            "hit_rate_at_10",
                            "coverage_at_10",
                            "diversity_at_10",
                        )
                    }
    return out


def _log_to_mlflow(
    cfg: dict[str, Any],
    summary: dict[str, Any],
    artifact_files: list[Path],
    tracking_uri: str | None,
    artifact_root: str | None,
    experiment_name: str,
) -> str:
    settings = resolve_mlflow_settings(
        cfg,
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
        experiment_name=experiment_name,
    )
    mlflow = _load_mlflow()
    mlflow.set_tracking_uri(settings.tracking_uri)
    existing = mlflow.get_experiment_by_name(settings.experiment_name)
    exp_id = (
        str(existing.experiment_id)
        if existing is not None
        else str(
            mlflow.create_experiment(
                settings.experiment_name, artifact_location=settings.artifact_uri
            )
        )
    )
    client = mlflow.tracking.MlflowClient(tracking_uri=settings.tracking_uri)
    tags = {
        "run_mode": "final_test_evaluation",
        "evaluation_split": "test",
        "evaluation_protocol": str(summary["protocol"]),
        "dataset_name": str(summary["dataset_name"]),
        "snapshot_id": str(summary["snapshot_id"]),
        "evaluation_period": str(summary["evaluation_period"]),
        "feature_cutoff": str(summary["feature_cutoff"]),
        "model_version": str(summary["model_version"]),
        "serving_deployed": "unchanged",
        **git_metadata(),
    }
    run = client.create_run(
        experiment_id=exp_id,
        run_name=f"{summary['dataset_name']}-{summary['protocol']}-test",
        tags=tags,
    )
    run_id = str(run.info.run_id)
    try:
        pairs = [(p, "evaluation") for p in artifact_files]
        validate_artifact_safety(pairs)
        final_metrics = summary["final_model_metrics"]
        for key, value in final_metrics.items():
            if value is not None:
                client.log_metric(run_id, f"test_{key}", float(value))
        client.log_metric(
            run_id, "peak_rss_mb", float(summary["resources"]["peak_rss_bytes"]) / 1e6
        )
        client.log_metric(
            run_id,
            "latency_mean_ms",
            float(summary["efficiency"]["mean_ms"]),
        )
        client.log_metric(
            run_id,
            "latency_p95_ms",
            float(summary["efficiency"]["p95_ms"]),
        )
        client.log_param(run_id, "final_model", str(summary["final_model_name"]))
        client.log_param(run_id, "protocol", str(summary["protocol"]))
        client.log_param(run_id, "feature_cutoff", str(summary["feature_cutoff"]))
        client.log_param(run_id, "test_users", str(summary["test_users"]))
        client.log_param(run_id, "test_distinct_pairs", str(summary["test_distinct_pairs"]))
        for path in artifact_files:
            client.log_artifact(run_id, str(path), artifact_path="evaluation")
        finish_run(client, run_id)
        return run_id
    except Exception as exc:
        record_failure_to_run(client, run_id, exc, stage="mlflow_final_eval")
        raise


def run_final_evaluation(
    config_path: str | Path,
    *,
    protocol: str = "frozen_serving_bundle",
    output_dir: Path | None = None,
    log_mlflow: bool = True,
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT,
) -> dict[str, Any]:
    """Run final held-out test evaluation and emit aggregate CSV/JSON reports only."""
    cfg = load_config(config_path)
    integrity = verify_temporal_integrity(cfg)
    name = integrity["dataset_name"]
    splits = PROJECT_ROOT / cfg["paths"]["gold_dir"] / name / "splits"

    out_root = output_dir or (PROJECT_ROOT / "reports/stage15_1" / f"{name}_{protocol}")
    out_root.mkdir(parents=True, exist_ok=True)

    with ResourceMonitor(hard_limit_gb=8) as monitor:
        state = _build_eval_state(cfg, protocol, integrity)
        catalog_items = set(state.catalog["article_id"].to_list())
        test_start = date.fromisoformat(integrity["boundaries"]["test_start"])

        pre_test_history = pl.concat(
            [
                pl.scan_parquet(splits / "train.parquet"),
                pl.scan_parquet(splits / "ranker_label.parquet"),
                pl.scan_parquet(splits / "validation.parquet"),
            ]
        )
        if (
            pre_test_history.filter((pl.col("t_dat") >= test_start).fill_null(True))
            .limit(1)
            .collect()
            .height
        ):
            raise ValueError("Pre-test history leaks into test window.")
        hist_counts = dict(
            pre_test_history.group_by("customer_id")
            .len("purchases")
            .collect()
            .iter_rows()
        )
        historical_all_articles = set(
            pre_test_history.select("article_id").unique().collect()["article_id"].to_list()
        )

        test_df = pl.read_parquet(splits / "test.parquet", columns=["customer_id", "article_id"])
        targets_df = (
            test_df.group_by("customer_id")
            .agg(pl.col("article_id").unique().alias("target"))
            .sort("customer_id")
        )
        test_users = targets_df["customer_id"].to_list()
        test_pairs: set[tuple[str, int]] = set(
            test_df.select("customer_id", "article_id").unique().iter_rows()
        )

        all_score_rows: list[dict[str, Any]] = []
        final_top_10_by_user: dict[str, set[int]] = {}
        lgbm_top_10_by_user: dict[str, set[int]] = {}
        candidates_by_user: dict[str, set[int]] = {}
        seen_by_user: dict[str, set[int]] = {}
        cold_users: set[str] = set()

        for user, target_list in targets_df.iter_rows():
            seg = _segment(int(hist_counts.get(user, 0)))
            user_seen: set[int] = set()
            rows, fail_info = _evaluate_user(
                state, user, set(target_list), catalog_items, seg, user_seen
            )
            all_score_rows.extend(rows)
            final_top_10_by_user[user] = fail_info["final_top_10"]
            lgbm_top_10_by_user[user] = fail_info["lgbm_top_10"]
            candidates_by_user[user] = fail_info["candidates"]
            seen_by_user[user] = user_seen
            if fail_info["cold"]:
                cold_users.add(user)

        scores = pl.DataFrame(
            all_score_rows,
            schema_overrides={
                "top_10": pl.List(pl.Int32),
                "candidate_ndcg": pl.Float64,
                **{f"eligible_{k}": pl.Float64 for k in USER_METRICS},
            },
        )
        failure_summary = classify_test_pairs(
            test_pairs,
            final_top_10_by_user=final_top_10_by_user,
            lgbm_top_10_by_user=lgbm_top_10_by_user,
            candidates_by_user=candidates_by_user,
            seen_by_user=seen_by_user,
            cold_users=cold_users,
            catalog_items=catalog_items,
            historical_all_articles=historical_all_articles,
        )

        # Aggregate tables (zero customer IDs persisted).
        tables: dict[str, pl.DataFrame] = {}
        for by_seg, key_name in [(False, "model_comparison"), (True, "segment_metrics")]:
            keys = ["model", "segment"] if by_seg else ["model"]
            extra = scores.group_by(keys).agg(
                pl.col(*EXTRA).mean(),
                pl.col("^eligible_.*$").mean(),
                pl.col("candidate_hit").sum().alias("candidate_hit_users"),
                pl.col("ndcg_at_10").filter(pl.col("candidate_hit")).mean().alias("ndcg_hit_users"),
                pl.col("candidate_ndcg").mean().alias("candidate_ndcg_hit_users"),
                pl.col("fewer_than_two").sum(),
                (pl.col("fill_rate") == 0).sum().alias("short_lists"),
            )
            agg = summarize(scores, len(catalog_items), by_segment=by_seg).join(extra, on=keys)
            tables[key_name] = agg.sort(keys)

        # Verify exposure constraints strictly on final reranked models.
        reranked_check = tables["model_comparison"].filter(
            pl.col("model").str.ends_with("_reranked")
        )
        for row in reranked_check.iter_rows(named=True):
            if (
                row["duplicate_rate"] != 0.0
                or row["seen_rate"] != 0.0
                or row["product_violation_rate"] != 0.0
                or row["category_violation_rate"] != 0.0
            ):
                raise ValueError(f"Constraint violation detected in {row['model']}: {row}")

        sel_lower = state.selected_experiment.lower()
        final_model_name = f"hybrid_{sel_lower}_lgbm_reranked"
        comparisons = [
            ("global_popularity", "als"),
            ("als", "hybrid_e"),
            ("als", "hybrid_c"),
            ("hybrid_e", "hybrid_e_lgbm"),
            ("hybrid_e_lgbm", "hybrid_e_lgbm_reranked"),
            ("als", final_model_name),
        ]
        if sel_lower != "e":
            comparisons.extend(
                [
                    ("als", f"hybrid_{sel_lower}"),
                    (f"hybrid_{sel_lower}", f"hybrid_{sel_lower}_lgbm"),
                    (f"hybrid_{sel_lower}_lgbm", final_model_name),
                ]
            )
        pivot_ndcg = scores.pivot(on="model", index="customer_id", values="ndcg_at_10").sort(
            "customer_id"
        )
        pivot_rec = scores.pivot(on="model", index="customer_id", values="recall_at_10").sort(
            "customer_id"
        )
        ci_rows: list[dict[str, Any]] = []
        for base_name, cand_name in comparisons:
            for metric, piv in [("ndcg_at_10", pivot_ndcg), ("recall_at_10", pivot_rec)]:
                ci = paired_bootstrap_ci(
                    piv[base_name].to_numpy().astype(np.float64),
                    piv[cand_name].to_numpy().astype(np.float64),
                    n_resamples=2000,
                    seed=42,
                )
                ci_rows.append(
                    {
                        "baseline": base_name,
                        "candidate": cand_name,
                        "metric": metric,
                        **ci,
                    }
                )
        bootstrap_df = pl.DataFrame(ci_rows)

        # Validation vs test pairing.
        val_ref = _load_validation_reference(cfg)
        val_test_rows: list[dict[str, Any]] = []
        test_lookup = {
            r["model"]: r for r in tables["model_comparison"].iter_rows(named=True)
        }
        for model_name, val_metrics in val_ref.items():
            if model_name not in test_lookup:
                continue
            trow = test_lookup[model_name]
            for metric, val_v in val_metrics.items():
                test_v = float(trow[metric])
                val_test_rows.append(
                    {
                        "model": model_name,
                        "metric": metric,
                        "validation": val_v,
                        "test": test_v,
                        "abs_diff": test_v - val_v,
                        "rel_diff_pct": ((test_v - val_v) / val_v * 100.0) if val_v > 0 else None,
                    }
                )
        val_vs_test_df = pl.DataFrame(val_test_rows)

        efficiency = _benchmark_latency_and_determinism(state, test_users)

        # Drop per-user scores from memory before serialization.
        del scores, all_score_rows, pivot_ndcg, pivot_rec
        gc.collect()

    resources = monitor.stats()
    final_row = test_lookup[final_model_name]
    final_metrics = {
        k: float(final_row[k])
        for k in (
            "recall_at_100",
            "recall_at_10",
            "ndcg_at_10",
            "hit_rate_at_10",
            "coverage_at_10",
            "diversity_at_10",
            "eligible_recall_at_100",
            "eligible_recall_at_10",
            "eligible_ndcg_at_10",
            "eligible_hit_rate_at_10",
            "short_lists",
            "recommendation_count",
        )
    }

    # Write aggregate CSVs and summary JSON (zero customer IDs).
    written_files: list[Path] = []
    for fname, df in [
        ("model_comparison.csv", tables["model_comparison"]),
        ("segment_metrics.csv", tables["segment_metrics"]),
        ("bootstrap_ci.csv", bootstrap_df),
        ("validation_vs_test.csv", val_vs_test_df),
    ]:
        p = out_root / fname
        df.write_csv(p)
        written_files.append(p)

    fail_path = out_root / "failure_analysis.csv"
    pl.DataFrame([{"dataset": name, "protocol": protocol, **failure_summary}]).write_csv(fail_path)
    written_files.append(fail_path)

    eval_period = f"{integrity['boundaries']['test_start']}..{integrity['end_date']}"
    summary: dict[str, Any] = {
        "dataset_name": name,
        "protocol": protocol,
        "snapshot_id": integrity["snapshot_id"],
        "model_version": state.model_version,
        "final_model_name": final_model_name,
        "feature_cutoff": str(state.cutoff),
        "evaluation_period": eval_period,
        "test_users": len(test_users),
        "test_distinct_pairs": len(test_pairs),
        "catalog_items": len(catalog_items),
        "integrity": integrity,
        "final_model_metrics": final_metrics,
        "failure_analysis": failure_summary,
        "efficiency": efficiency,
        "resources": resources,
        "mlflow_run_id": None,
    }
    summary_path = out_root / "summary.json"
    write_json(summary_path, summary)
    written_files.append(summary_path)

    if log_mlflow:
        summary["mlflow_run_id"] = _log_to_mlflow(
            cfg,
            summary,
            written_files,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            experiment_name=experiment_name,
        )
        write_json(summary_path, summary)

    # Free heavy evaluation state cleanly between sequential runs.
    del state
    gc.collect()
    return summary
