from __future__ import annotations

import math
from datetime import date, timedelta
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.models.hybrid import (
    EXPERIMENTS,
    HYBRID_FEATURES,
    POOL_SCHEMA,
    SOURCES,
    fuse,
    overlap,
    pool_rows,
)
from hm_recsys.models.item_to_item import ItemSettings, ItemToItem
from hm_recsys.models.popularity import Popularity
from hm_recsys.models.ranker import fit_ranker, load_booster, matrix
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.ranker import ranker_parameters
from hm_recsys.pipelines.ranker_data import read_json, training_groups, validate_period, write_json
from hm_recsys.pipelines.ranker_evaluation import evaluate
from hm_recsys.pipelines.ranking import (
    FEATURES,
    KEYS,
    checked_mapping,
    feature_tables,
    ranking_rows,
)
from hm_recsys.utils.artifacts import snapshot_id, train_digest


def write_sources(
    history: pl.LazyFrame, recipients: pl.DataFrame, cutoff: date, cfg: dict[str, Any], folder: Path
) -> dict[str, Any]:
    start = perf_counter()
    settings = cfg["hybrid"]
    if history.filter((pl.col("t_dat") >= cutoff).fill_null(True)).limit(1).collect().height:
        raise ValueError("Candidate history crosses its cutoff.")
    model_history = history.filter(pl.col("item_idx").is_not_null())
    als = ALSModel.fit(
        model_history,
        ALSSettings(
            **cfg["als"],
            random_state=cfg["project"]["random_seed"],
            num_threads=cfg["resources"]["threads"],
        ),
    )
    als_fit_end = perf_counter()
    neighbors = ItemToItem.fit(model_history, ItemSettings(**cfg["item_to_item"]))
    neighbor_fit_end = perf_counter()
    recent_history = model_history.filter(pl.col("t_dat") >= cutoff - timedelta(days=28))
    recent = (
        Popularity.fit(recent_history).global_items
        if recent_history.limit(1).collect().height
        else []
    )
    mapping = dict(als.items.select("article_id", "item_idx").iter_rows())
    if list(sorted(mapping, key=mapping.__getitem__)) != sorted(mapping):
        raise ValueError("RRF tie-breaking requires article-sorted temporal item indices.")
    fit_seconds = perf_counter() - start
    latency: list[float] = []
    source_times = dict.fromkeys(SOURCES, 0.0)
    k = settings["source_k"]
    with TemporaryDirectory(dir=folder) as temp:
        for part, batch in enumerate(recipients.iter_slices(settings["batch_size"])):
            rows = []
            for user, customer, previous in batch.iter_rows():
                began = perf_counter()
                seen = set(previous or [])
                pure, scores, _ = als.recommend(customer)
                t = perf_counter()
                source_times["als"] += t - began
                items, sims = neighbors.scored(seen)
                t2 = perf_counter()
                source_times["item_to_item"] += t2 - t
                recent_list = list(islice((i for i in recent if i not in seen), k))
                t3 = perf_counter()
                source_times["recent_popularity"] += t3 - t2
                global_list = list(islice((i for i in als.global_items if i not in seen), k))
                source_times["global_popularity"] += perf_counter() - t3
                rows.extend(
                    pool_rows(
                        user, pure, scores, items, sims, recent_list, global_list, mapping, seen, k
                    )
                )
                latency.append(perf_counter() - began)
            pl.DataFrame(rows, schema=POOL_SCHEMA, orient="row").sort(KEYS).write_parquet(
                Path(temp) / f"{part:05}.parquet"
            )
        pl.scan_parquet(Path(temp) / "*.parquet").sink_parquet(folder / "sources.parquet")
    return dict(
        seconds=perf_counter() - start,
        fit_seconds=fit_seconds,
        source_query_seconds=source_times,
        als_fit_seconds=als_fit_end - start,
        item_fit_seconds=neighbor_fit_end - als_fit_end,
        recent_fit_seconds=fit_seconds - (neighbor_fit_end - start),
        mean_ms=float(np.mean(latency) * 1000),
        p95_ms=float(np.percentile(latency, 95) * 1000),
    )


def prepare(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    name, paths = cfg["sample"]["name"], cfg["paths"]
    splits = PROJECT_ROOT / paths["gold_dir"] / name / "splits"
    silver = PROJECT_ROOT / paths["silver_dir"] / name
    manifests = PROJECT_ROOT / paths["manifest_dir"]
    snap = read_json(manifests / f"{name}_snapshot.json")
    split = read_json(manifests / f"{name}_temporal_split.json")
    if (
        "split_dates" not in snap
        or snap["snapshot_id"] != snapshot_id(splits)
        or (
            split["snapshot_id"] != snap["snapshot_id"]
            or any(v != snap["split_dates"][k] for k, v in split["boundaries"].items())
        )
    ):
        raise ValueError("Expected matching Stage 10.1 temporal snapshot and boundaries.")
    labels, valid, end = [
        date.fromisoformat(split["boundaries"][k])
        for k in ("label_start", "validation_start", "test_start")
    ]
    keys = ["train", "ranker_label", "validation"]
    frames = [pl.scan_parquet(splits / f"{k}.parquet") for k in keys]
    hashes = {k: train_digest(splits / f"{k}.parquet") for k in keys}
    for frame, key, lo, hi in zip(
        frames, keys, [None, labels, valid], [labels, valid, end], strict=True
    ):
        validate_period(frame, lo, hi, split["splits"][key]["rows"])
    articles = pl.scan_parquet(silver / "articles.parquet")
    refs = pl.concat(frames)
    checked_mapping(silver, "customer_id", "user_idx", refs, evaluation_users=True)
    checked_mapping(silver, "article_id", "item_idx", refs, allow_unmapped=True)
    articles.select("item_idx", "article_id", "product_code", "product_type_no").sink_parquet(
        root / "catalog.parquet"
    )
    catalog = articles.select("article_id")
    result = {}
    for period, history, target, cutoff, history_keys in [
        ("train", frames[0], frames[1], labels, keys[:1]),
        ("validation", pl.concat(frames[:2]), frames[2], valid, keys[:2]),
    ]:
        folder = root / period
        folder.mkdir()
        seen = history.group_by("user_idx").agg(
            pl.len().alias("purchases"), pl.col("article_id").unique().alias("seen")
        )
        audience = history if period == "train" else target
        recipients = (
            audience.select("user_idx", "customer_id")
            .unique()
            .join(seen.select("user_idx", "seen"), on="user_idx", how="left")
            .sort("user_idx")
            .collect()
        )
        identity = dict(
            snapshot_id=snap["snapshot_id"],
            cutoff=str(cutoff),
            period=period,
            history={k: hashes[k] for k in history_keys},
            target_hash=hashes["ranker_label" if period == "train" else "validation"],
            als=cfg["als"],
            neighbors=cfg["item_to_item"],
            source_k=cfg["hybrid"]["source_k"],
            seed=cfg["project"]["random_seed"],
            threads=cfg["resources"]["threads"],
        )
        usage = write_sources(history, recipients, cutoff, cfg, folder)
        identity["source_sha256"] = train_digest(folder / "sources.parquet")
        write_json(folder / "cache.json", identity)
        start = perf_counter()
        u, i = feature_tables(
            history, articles.select("article_id", "product_type_no"), cutoff, [7, 28]
        )
        u.sink_parquet(folder / "users.parquet")
        i.filter(pl.col("item_idx").is_not_null()).sink_parquet(folder / "items.parquet")
        usage["feature_tables_seconds"] = perf_counter() - start
        truth = target.group_by("user_idx").agg(pl.col("article_id").unique().alias("relevant"))
        truth.join(seen, on="user_idx", how="left").select(
            "user_idx", "relevant", "purchases", "seen"
        ).sort("user_idx").sink_parquet(folder / "truth.parquet")
        pairs = target.select(*KEYS, "article_id").unique()
        pairs.drop("article_id").drop_nulls().sink_parquet(folder / "labels.parquet")
        eligible = (
            pairs.join(catalog, on="article_id", how="semi")
            .join(
                history.select("user_idx", "article_id").unique(),
                on=["user_idx", "article_id"],
                how="anti",
            )
            .join(recipients.lazy().select("user_idx"), on="user_idx", how="semi")
        )
        usage["eligible_pairs"] = eligible.select(pl.len()).collect().item()
        result[period] = dict(identity=identity, usage=usage, recipients=recipients.height)
    return result


def candidate_stats(
    folder: Path,
    period: Path,
    candidates: pl.LazyFrame,
    active: tuple[str, ...],
    meta: dict[str, Any],
    catalog_size: int,
) -> dict[str, Any]:
    labels = pl.scan_parquet(period / "labels.parquet")
    pool = pl.scan_parquet(period / "sources.parquet")
    truth = pl.scan_parquet(period / "truth.parquet")
    hits = candidates.join(labels, on=KEYS, how="semi").select(KEYS)
    union = pool.filter(pl.any_horizontal([pl.col(f"{s}_rank").is_not_null() for s in active]))
    union_hits = union.join(labels, on=KEYS, how="semi")
    total = (
        candidates.select(
            pl.len(),
            pl.col("item_idx").n_unique().alias("items"),
            pl.col("is_fallback").sum().alias("fill"),
        )
        .collect()
        .row(0)
    )
    per = candidates.group_by("user_idx").agg(
        pl.len().alias("n"),
        pl.col("item_idx").n_unique().alias("unique"),
        pl.col("is_fallback").any().alias("fallback"),
    )
    counts = (
        per.select(
            pl.len().alias("users"),
            (pl.col("n") == 100).sum().alias("full"),
            pl.col("fallback").sum(),
            ((pl.col("n") > 100) | (pl.col("unique") != pl.col("n"))).any().alias("invalid"),
        )
        .collect()
        .row(0, named=True)
    )
    users = meta["recipients"]
    if counts["invalid"]:
        raise ValueError("Duplicate candidates or over-budget list.")

    def hit_count(rows: pl.LazyFrame) -> int:
        return int(rows.select(pl.len()).collect().item())

    summary = (
        truth.select("user_idx", pl.col("relevant").list.len().alias("actual"))
        .join(hits.group_by("user_idx").len("hits"), on="user_idx", how="left")
        .join(union_hits.group_by("user_idx").len("union_hits"), on="user_idx", how="left")
        .fill_null(0)
    )
    metrics = (
        summary.select(
            (pl.col("hits") / pl.col("actual")).mean().alias("recall_at_100"),
            (pl.col("union_hits") / pl.col("actual")).mean().alias("union_recall"),
            (pl.col("hits") > 0).mean().alias("hit_rate_at_100"),
            (pl.col("hits") > 0).sum().alias("candidate_hit_users"),
            pl.col("actual").sum().alias("actual_pairs"),
        )
        .collect()
        .row(0, named=True)
    )
    pure = pool.filter(pl.col("als_rank").is_not_null()).join(labels, on=KEYS, how="semi")
    baseline_path = folder.parent / "A" / period.name / "candidates.parquet"
    if folder.name == "A" or not baseline_path.exists():
        baseline = hits
    else:
        baseline = pl.scan_parquet(baseline_path).join(labels, on=KEYS, how="semi")
    gained = hit_count(hits.join(baseline, on=KEYS, how="anti"))
    lost = hit_count(baseline.join(hits, on=KEYS, how="anti"))
    n = hit_count(hits)
    return dict(
        **metrics,
        positive_rows=n,
        union_hits=hit_count(union_hits),
        pure_als_lost=hit_count(pure.join(hits, on=KEYS, how="anti")),
        union_extra_vs_pure_als=hit_count(union_hits.join(pure, on=KEYS, how="anti")),
        gained_vs_A=gained,
        lost_vs_A=lost,
        net_gain=gained - lost,
        total_rows=total[0],
        coverage_at_100=total[1] / catalog_size,
        mean_candidates=total[0] / users,
        candidate_fill_rate=counts["full"] / users,
        fallback_user_rate=counts["fallback"] / users,
        fallback_rows=total[2],
        eligible_pairs=meta["usage"]["eligible_pairs"],
        eligible_pair_inclusion=n / meta["usage"]["eligible_pairs"]
        if meta["usage"]["eligible_pairs"]
        else None,
    )


def checked_cache(folder: Path, expected: dict[str, Any]) -> pl.LazyFrame:
    identity = read_json(folder / "cache.json")
    path = folder / "sources.parquet"
    if (
        identity != expected
        or identity["period"] != folder.name
        or identity["source_sha256"] != train_digest(path)
    ):
        raise ValueError("Incompatible candidate cache.")
    return pl.scan_parquet(path)


def datasets(
    root: Path, exp: str, cfg: dict[str, Any], shared: dict[str, Any], catalog_size: int
) -> dict[str, Any]:
    folder = root / exp
    result: dict[str, Any] = {"fusion_seconds": 0.0, "feature_seconds": 0.0}
    active = EXPERIMENTS[exp]
    for period in ("train", "validation"):
        source = root / period
        output = folder / period
        output.mkdir()
        meta = shared[period]
        pool = checked_cache(source, meta["identity"])
        start = perf_counter()
        # Source rows are ordered by user. Keep whole user groups within each batch.
        recipients = (
            pl.scan_parquet(source / "sources.parquet")
            .select("user_idx")
            .unique()
            .sort("user_idx")
            .collect()
        )
        with TemporaryDirectory(dir=output) as tmp:
            for part, batch in enumerate(recipients.iter_slices(cfg["hybrid"]["batch_size"])):
                subset = pool.filter(
                    pl.col("user_idx").is_between(batch.item(0, 0), batch.item(-1, 0))
                )
                fuse(subset, active, cfg["hybrid"]).sink_parquet(Path(tmp) / f"{part:05}.parquet")
            pl.scan_parquet(Path(tmp) / "*.parquet").sink_parquet(output / "candidates.parquet")
        result["fusion_seconds"] += perf_counter() - start
        candidates = pl.scan_parquet(output / "candidates.parquet")
        result[period] = candidate_stats(folder, source, candidates, active, meta, catalog_size)
        start = perf_counter()
        base = candidates.with_columns(
            pl.col("als_score").alias("score"),
            pl.col("hybrid_rank" if exp == "A" else "als_rank").alias("rank"),
        )
        # In A only, the ranker receives the legacy ALS+fallback position as its rank feature.
        labels = pl.scan_parquet(source / "labels.parquet")
        enriched = ranking_rows(
            base,
            pl.scan_parquet(source / "users.parquet"),
            pl.scan_parquet(source / "items.parquet"),
            labels,
            list(FEATURES),
            source_code=pl.sum_horizontal(
                [pl.col(f"is_{s}").cast(pl.UInt8) * (1 << i) for i, s in enumerate(SOURCES)]
                + [pl.col("is_fallback").cast(pl.UInt8) * 16]
            ),
        )
        enriched = enriched.drop("missing_category").join(
            candidates.select(*KEYS, *HYBRID_FEATURES), on=KEYS, validate="1:1"
        )
        if period == "validation":
            enriched = enriched.join(
                pl.scan_parquet(root / "catalog.parquet"), on="item_idx", validate="m:1"
            ).with_columns(
                pl.col(
                    "user_purchase_count",
                    "user_recent_7d_count",
                    "user_recent_28d_count",
                    "user_unique_item_count",
                ).fill_null(0)
            )
        filename = "ranking_dataset.parquet" if period == "train" else "validation.parquet"
        enriched.sort("user_idx", "hybrid_rank").sink_parquet(folder / filename, engine="streaming")
        result["feature_seconds"] += perf_counter() - start
    (folder / "truth.parquet").hardlink_to(root / "validation/truth.parquet")
    return result


def train_and_score(
    root: Path,
    folder: Path,
    source: Path,
    cfg: dict[str, Any],
    expanded: bool,
    catalog_size: int,
    stats: dict[str, Any],
) -> None:
    features = {**FEATURES, **(HYBRID_FEATURES if expanded else {})}
    train, groups = training_groups(pl.scan_parquet(source / "ranking_dataset.parquet"))
    train = train.sort("user_idx", "hybrid_rank")
    valid = pl.read_parquet(source / "validation.parquet")
    if train.schema != valid.select(train.columns).schema:
        raise ValueError("Training and validation feature schemas disagree.")
    params = ranker_parameters(cfg, cfg["ranker"]["compact"])
    start = perf_counter()
    model, _ = fit_ranker(train, valid, params, cfg["ranker"], features)
    stats["training_seconds"] = perf_counter() - start
    model.booster_.save_model(str(folder / "model.txt"), num_iteration=model.best_iteration_)
    booster = load_booster(folder / "model.txt", features)
    probe = matrix(valid.head(100), features)
    if not np.allclose(
        model.booster_.predict(probe, num_threads=params["n_jobs"]),
        booster.predict(probe, num_threads=params["n_jobs"]),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("Ranker reload changed predictions.")
    write_json(
        folder / "feature_schema.json",
        dict(features=list(features), dtypes=[str(v) for v in features.values()]),
    )
    write_json(
        folder / "model_metadata.json",
        dict(
            parameters=params,
            groups=groups,
            best_iteration=model.best_iteration_,
            dataset=source.name,
            training_sha256=train_digest(source / "ranking_dataset.parquet"),
            model_sha256=train_digest(folder / "model.txt"),
        ),
    )
    pl.DataFrame(
        dict(
            feature=booster.feature_name(),
            gain=booster.feature_importance("gain"),
            split=booster.feature_importance("split"),
        )
    ).sort("gain", descending=True).write_csv(folder / "feature_importance.csv")
    stats["quality"] = dict(
        **groups,
        negative_rows=groups["total_rows"] - groups["positive_rows"],
        positive_ratio=groups["positive_rows"] / groups["total_rows"],
        avg_positive_per_user=groups["positive_rows"] / groups["total_groups"],
    )
    stats.update(
        evaluate(booster, source, folder, cfg, catalog_size, features, root / "catalog.parquet")
    )


def run_hybrid_experiments(config_path: Path) -> Path:
    cfg = load_config(config_path)
    h = cfg["hybrid"]
    if (
        h["source_k"] != 100
        or h["candidate_k"] != 100
        or cfg["als"]["candidate_k"] != 100
        or cfg["item_to_item"]["candidates_per_user"] != 100
        or h["rrf_k"] <= 0
        or h["batch_size"] < 1
        or set(h["weights"]) != set(SOURCES)
        or any(not math.isfinite(w) or w <= 0 for w in h["weights"].values())
    ):
        raise ValueError("Invalid fixed-budget hybrid experiment configuration.")
    parent: Path = PROJECT_ROOT / cfg["paths"]["artifact_dir"] / cfg["sample"]["name"] / "hybrid"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / uuid4().hex
    began = perf_counter()
    with TemporaryDirectory(dir=parent) as tmp:
        root = Path(tmp) / "run"
        root.mkdir()
        with ResourceMonitor() as monitor:
            shared = prepare(cfg, root)
            size = pl.read_parquet(root / "catalog.parquet").height
            for period in shared:
                path = root / period
                overlap(
                    pl.scan_parquet(path / "sources.parquet"),
                    pl.scan_parquet(path / "labels.parquet"),
                ).write_csv(path / "candidate_overlap.csv")
                pool = pl.scan_parquet(path / "sources.parquet").join(
                    pl.scan_parquet(path / "labels.parquet").with_columns(
                        pl.lit(True).alias("hit")
                    ),
                    on=KEYS,
                    how="left",
                )
                unique = (
                    pl.sum_horizontal(
                        [pl.col(f"{s}_rank").is_not_null().cast(pl.UInt8) for s in SOURCES]
                    )
                    == 1
                )
                contributions = []
                for s in SOURCES:
                    member = pl.col(f"{s}_rank").is_not_null()
                    hits = pl.col("hit").fill_null(False)
                    contributions.append(
                        dict(
                            source=s,
                            **pool.select(
                                member.sum().alias("candidates"),
                                (member & hits).sum().alias("positives"),
                                (member & unique).sum().alias("exclusive_candidates"),
                                (member & hits & unique).sum().alias("exclusive_positives"),
                                (member & hits & pl.col("als_rank").is_null())
                                .sum()
                                .alias("extra_vs_als"),
                            )
                            .collect()
                            .row(0, named=True),
                        )
                    )
                pl.DataFrame(contributions).write_csv(path / "source_contribution.csv")

        write_json(root / "experiment_config.json", dict(config=cfg, periods=shared))
        write_json(root / "shared_resource_usage.json", monitor.stats())
        summaries = []
        retrieval = []
        resources = []
        quality_rows = []
        best = ""
        best_score = -1.0
        for exp in [*EXPERIMENTS, "extended"]:
            folder = root / exp
            folder.mkdir()
            source = root / best if exp == "extended" else folder
            with ResourceMonitor() as monitor:
                if exp != "extended":
                    stats = datasets(root, exp, cfg, shared, size)
                    write_json(folder / "candidate_statistics.json", stats)
                    for period in shared:
                        retrieval.append(dict(experiment=exp, period=period, **stats[period]))
                else:
                    stats = {"fusion_seconds": 0.0, "feature_seconds": 0.0}
                train_and_score(root, folder, source, cfg, exp == "extended", size, stats)
                quality_rows.append(dict(experiment=exp, **stats["quality"]))
                scores = pl.read_csv(folder / "overall.csv").with_columns(
                    pl.lit(exp).alias("experiment")
                )
                summaries.append(scores)
                score = scores.filter(pl.col("model") == "lightgbm")["ndcg_at_10"].item()
                if exp in ("B", "C", "D", "E") and score > best_score:
                    best, best_score = exp, score
            costs = dict(
                **monitor.stats(),
                **{k: v for k, v in stats.items() if not isinstance(v, dict)},
                artifact_bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            )
            write_json(folder / "resource_usage.json", costs)
            write_json(
                folder / "experiment_config.json",
                dict(
                    sources=EXPERIMENTS[source.name],
                    hybrid=h,
                    feature_count=20 if exp == "extended" else 13,
                    snapshot_id=shared["train"]["identity"]["snapshot_id"],
                ),
            )
            resources.append(dict(experiment=exp, **costs))
        pl.concat(summaries).write_csv(root / "ranking_comparison.csv")
        result = pl.DataFrame(retrieval)
        result.write_csv(root / "retrieval_comparison.csv")
        result.select(
            "experiment",
            "period",
            "union_hits",
            "pure_als_lost",
            "union_extra_vs_pure_als",
            "gained_vs_A",
            "lost_vs_A",
            "net_gain",
        ).write_csv(root / "candidate_contribution.csv")
        pl.DataFrame(quality_rows).write_csv(root / "training_quality.csv")
        pl.DataFrame(resources).write_csv(root / "resource_comparison.csv")
        write_json(
            root / "resource_usage.json",
            dict(end_to_end_seconds=perf_counter() - began, selected_hybrid=best),
        )
        root.rename(output)
    return output


def run_selected_hybrid(config_path: Path, experiment: str | None = None) -> Path:
    """Train and evaluate only the configured hybrid experiment with extended features."""
    cfg = load_config(config_path)
    h = cfg["hybrid"]
    if (
        h["source_k"] != 100
        or h["candidate_k"] != 100
        or cfg["als"]["candidate_k"] != 100
        or cfg["item_to_item"]["candidates_per_user"] != 100
        or h["rrf_k"] <= 0
        or h["batch_size"] < 1
        or set(h["weights"]) != set(SOURCES)
        or any(not math.isfinite(w) or w <= 0 for w in h["weights"].values())
    ):
        raise ValueError("Invalid fixed-budget hybrid experiment configuration.")
    exp = experiment or str(cfg["serving"]["experiment"])
    if exp not in EXPERIMENTS:
        raise ValueError(f"Unsupported hybrid experiment: {exp}")
    parent: Path = PROJECT_ROOT / cfg["paths"]["artifact_dir"] / cfg["sample"]["name"] / "hybrid"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / uuid4().hex
    began = perf_counter()
    with TemporaryDirectory(dir=parent) as tmp:
        root = Path(tmp) / "run"
        root.mkdir()
        with ResourceMonitor() as shared_monitor:
            shared = prepare(cfg, root)
            size = pl.read_parquet(root / "catalog.parquet").height
        write_json(root / "experiment_config.json", dict(config=cfg, periods=shared))
        write_json(root / "shared_resource_usage.json", shared_monitor.stats())
        with ResourceMonitor() as train_monitor:
            (root / exp).mkdir()
            stats = datasets(root, exp, cfg, shared, size)
            write_json(root / exp / "candidate_statistics.json", stats)
            extended_dir = root / "extended"
            extended_dir.mkdir()
            train_and_score(root, extended_dir, root / exp, cfg, True, size, stats)
        costs = dict(
            **train_monitor.stats(),
            **{k: v for k, v in stats.items() if not isinstance(v, dict)},
            artifact_bytes=sum(p.stat().st_size for p in extended_dir.rglob("*") if p.is_file()),
        )
        write_json(extended_dir / "resource_usage.json", costs)
        write_json(
            extended_dir / "experiment_config.json",
            dict(
                sources=EXPERIMENTS[exp],
                hybrid=h,
                feature_count=20,
                snapshot_id=shared["train"]["identity"]["snapshot_id"],
            ),
        )
        write_json(
            root / "resource_usage.json",
            dict(
                end_to_end_seconds=perf_counter() - began,
                selected_hybrid=exp,
                run_mode="selected_only",
            ),
        )
        root.rename(output)
    return output
