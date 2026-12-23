import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from hm_recsys.config import PROJECT_ROOT
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.pipelines.als import CANDIDATE_SCHEMA
from hm_recsys.pipelines.item_to_item import check_model_snapshot, train_digest
from hm_recsys.pipelines.ranking import (
    FEATURES,
    KEYS,
    ORDER,
    checked_mapping,
    count,
    feature_tables,
    ranking_rows,
)


def read_json(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def validate_period(frame: pl.LazyFrame, start: date | None, end: date, rows: int) -> None:
    valid = pl.col("t_dat") < end
    if start is not None:
        valid &= pl.col("t_dat") >= start
    if frame.select(pl.len(), valid.fill_null(False).all()).collect().row(0) != (rows, True):
        raise ValueError("Input split has unexpected dates or row count.")


def training_groups(rows: pl.LazyFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    summary = (
        rows.group_by("user_idx")
        .agg(
            pl.len().alias("n"),
            pl.col("target").sum().alias("p"),
            pl.col("item_idx").n_unique().alias("items"),
            pl.col("target").is_in([0, 1]).fill_null(False).all().alias("binary"),
        )
        .collect(engine="streaming")
    )
    if summary.filter(
        (pl.col("n") > 100) | (pl.col("n") != pl.col("items")) | ~pl.col("binary")
    ).height:
        raise ValueError("Invalid candidate group or target.")
    mixed = summary.filter((pl.col("p") > 0) & (pl.col("p") < pl.col("n")))
    if mixed.is_empty():
        raise ValueError("No mixed-label groups for LambdaRank.")
    train = (
        rows.join(mixed.lazy().select("user_idx"), on="user_idx", how="semi").sort(ORDER).collect()
    )
    return train, dict(
        total_groups=summary.height,
        total_rows=summary["n"].sum(),
        positive_rows=summary["p"].sum(),
        all_zero=(summary["p"] == 0).sum(),
        all_one=(summary["p"] == summary["n"]).sum(),
        effective_groups=mixed.height,
        effective_ratio=mixed.height / summary.height,
        training_rows=train.height,
    )


def label_coverage(
    train: pl.LazyFrame,
    labels: pl.LazyFrame,
    rows: pl.LazyFrame,
    prelimit: pl.LazyFrame | None = None,
    *,
    fallback: bool = False,
) -> dict[str, Any]:
    keys = ["customer_id", "article_id"] if prelimit is not None else KEYS
    pairs = labels.select(keys).unique()
    hits = rows.filter(pl.col("target") == 1).select(keys)
    actual = rows.select(keys).join(pairs, on=keys, how="semi")
    n = count(hits)
    if count(actual) != n or count(hits.join(pairs, on=keys, how="anti")):
        raise ValueError("Stage 9 targets disagree with label pairs.")
    remaining = pairs.join(hits, on=keys, how="anti")
    total = count(pairs)
    stats = {}
    if not fallback:
        users = train.select(keys[0]).unique()
        stats["cold_user"] = count(remaining.join(users, on=keys[0], how="anti"))
        remaining = remaining.join(users, on=keys[0], how="semi")
    catalog = train.select(keys[1]).unique()
    outside = remaining.join(catalog, on=keys[1], how="anti")
    if prelimit is None:
        stats["cold_item"] = count(outside)
    else:
        stats["cold_item"] = count(outside.join(prelimit, on=keys[1], how="anti"))
        stats["catalog_excluded"] = count(outside.join(prelimit, on=keys[1], how="semi"))
    remaining = remaining.join(catalog, on=keys[1], how="semi")
    seen = train.select(keys).unique()
    stats["previously_purchased"] = count(remaining.join(seen, on=keys, how="semi"))
    missed = count(remaining.join(seen, on=keys, how="anti"))
    stats["eligible_als_miss"] = missed
    if sum(stats.values()) + n != total:
        raise ValueError("Label coverage counts disagree.")
    return dict(
        **stats,
        total=total,
        included=n,
        eligible=n + missed,
        overall_rate=n / total,
        eligible_rate=n / (n + missed) if n + missed else None,
    )


def prepare(
    config: dict[str, Any], stage: Path, dataset_dir: Path | None
) -> tuple[pl.DataFrame, dict[str, Any]]:
    name, paths = config["sample"]["name"], config["paths"]
    gold = PROJECT_ROOT / paths["gold_dir"] / name
    if dataset_dir is None:
        options = list((gold / "ranking").glob("*/ranking_metadata.json"))
        if len(options) != 1:
            raise ValueError("Select a Stage 9 run with --dataset-dir.")
        dataset_dir = options[0].parent
    source = dataset_dir / "ranking_dataset.parquet"
    rows = pl.scan_parquet(source)
    meta = read_json(dataset_dir / "ranking_metadata.json")
    schema = read_json(dataset_dir / "feature_schema.json")
    manifest_dir = PROJECT_ROOT / paths["manifest_dir"]
    snapshot = read_json(manifest_dir / f"{name}_snapshot.json")
    manifest = read_json(manifest_dir / f"{name}_temporal_split.json")
    boundaries = manifest["boundaries"]
    start, cutoff, end = [
        date.fromisoformat(boundaries[k]) for k in ("label_start", "validation_start", "test_start")
    ]
    splits = gold / "splits"
    train_path = splits / "train.parquet"
    train, label, valid = [
        pl.scan_parquet(splits / f"{key}.parquet")
        for key in ("train", "ranker_label", "validation")
    ]
    for frame, key, lo, hi in [
        (train, "train", None, start),
        (label, "ranker_label", start, cutoff),
        (valid, "validation", cutoff, end),
    ]:
        validate_period(frame, lo, hi, manifest["splits"][key]["rows"])
    als = Path(meta["als_model"])
    check_model_snapshot(train_path, als)
    digest = train_digest(train_path)
    expected_schema = {k: str(v) for k, v in FEATURES.items()}
    actual_schema = {k: str(v) for k, v in rows.collect_schema().items()}
    if (
        meta["dataset"] != name
        or meta["snapshot_id"] != snapshot["snapshot_id"]
        or not als.is_relative_to(PROJECT_ROOT / paths["artifact_dir"] / name / "als")
        or meta["train_sha256"] != digest
        or (als / "train.sha256").read_text() != digest
        or meta["feature_cutoff"] != str(start)
        or meta["label_start"] != str(start)
        or meta["label_end_exclusive"] != str(cutoff)
        or schema["columns"] != actual_schema
        or [k for k in actual_schema if k in FEATURES] != list(FEATURES)
        or any(
            s["features"] != list(FEATURES) or s["feature_dtypes"] != expected_schema
            for s in (schema, meta)
        )
        or any(actual_schema.get(k) != v for k, v in expected_schema.items())
    ):
        raise ValueError("Stage 9 dataset, model, period or feature schema mismatch.")
    training, stats = training_groups(rows)
    if (
        stats["positive_rows"] != meta["positive_rows"]
        or stats["total_rows"] != meta["ranking_rows"]
        or stats["total_rows"] - stats["positive_rows"] != meta["negative_rows"]
        or stats["effective_groups"] != meta["users_with_both"]
    ):
        raise ValueError("Stage 9 target distribution mismatch.")
    history = pl.concat([train, label])
    silver = PROJECT_ROOT / paths["silver_dir"] / name
    refs = pl.concat([history, valid])
    temporal = "split_dates" in snapshot
    um = checked_mapping(silver, "customer_id", "user_idx", refs, evaluation_users=temporal)
    im = checked_mapping(silver, "article_id", "item_idx", refs, allow_unmapped=temporal)
    prelimit = None
    if "split_dates" in snapshot:
        if manifest.get("snapshot_id") != snapshot["snapshot_id"]:
            raise ValueError("Split and snapshot mismatch.")
        prelimit = pl.scan_parquet(silver / "prelimit_items.parquet")
        coverage = label_coverage(
            train, label, rows.join(um, on="user_idx").join(im, on="item_idx"), prelimit
        )
    else:
        coverage = label_coverage(train, label, rows)
    model_history = history.filter(pl.col("item_idx").is_not_null())
    history_path = stage / "history.parquet"
    model_history.sink_parquet(history_path)
    settings = ALSSettings(
        **config["als"],
        random_state=config["project"]["random_seed"],
        num_threads=config["resources"]["threads"],
    )
    model = ALSModel.fit(model_history, settings)
    model.save(stage / "validation_als", train_digest(history_path))
    catalog = len(model.global_items)
    recipients = valid.select("customer_id").unique().sort("customer_id").collect()
    parts = stage / "candidates"
    parts.mkdir()
    for part, batch in enumerate(recipients.iter_slices(config["ranker"]["batch_users"])):
        records: list[tuple[str, int, int, float | None, str]] = []
        for customer in batch["customer_id"]:
            pure, scores, fill = model.recommend(customer)
            records.extend(
                (customer, item, i, score, "als")
                for i, (item, score) in enumerate(zip(pure, scores, strict=True), 1)
            )
            records.extend(
                (customer, item, i, None, "global_popularity")
                for i, item in enumerate(fill, len(pure) + 1)
            )
        pl.DataFrame(records, schema=CANDIDATE_SCHEMA, orient="row").write_parquet(
            parts / f"{part:05}.parquet"
        )
    del model
    mapped = (
        pl.scan_parquet(parts / "*.parquet").join(um, on="customer_id").join(im, on="article_id")
    )
    articles = pl.scan_parquet(silver / "articles.parquet")
    users, items = feature_tables(
        history, articles.select("article_id", "product_type_no"), cutoff, [7, 28]
    )
    result = ranking_rows(mapped, users, items, valid.select(KEYS).unique(), list(FEATURES))
    result.with_columns(
        pl.col(
            "user_purchase_count",
            "user_recent_7d_count",
            "user_recent_28d_count",
            "user_unique_item_count",
        ).fill_null(0)
    ).drop("missing_category").join(
        articles.select(
            "item_idx", "article_id", "product_code", config["reranking"]["category_column"]
        ),
        on="item_idx",
        validate="m:1",
    ).sort(ORDER).sink_parquet(stage / "validation.parquet")
    valid.group_by("user_idx").agg(pl.col("article_id").unique().alias("relevant")).join(
        history.group_by("user_idx").agg(
            pl.len().alias("purchases"), pl.col("article_id").unique().alias("seen")
        ),
        on="user_idx",
        how="left",
    ).sort("user_idx").sink_parquet(stage / "truth.parquet")
    truth = pl.scan_parquet(stage / "truth.parquet")
    if count(truth) != recipients.height or count(truth.explode("relevant")) != count(
        valid.select("customer_id", "article_id").unique()
    ):
        raise ValueError("Validation ground truth lost raw purchase pairs.")
    validation_coverage = {}
    if prelimit is not None:
        valid_rows = pl.scan_parquet(stage / "validation.parquet").join(um, on="user_idx")
        validation_coverage = label_coverage(
            model_history, valid, valid_rows, prelimit, fallback=True
        )
        validation_coverage["cold_users"] = count(
            recipients.lazy().join(
                model_history.select("customer_id").unique(), on="customer_id", how="anti"
            )
        )
    return training, dict(
        validation_coverage=validation_coverage,
        dataset=name,
        snapshot_id=meta["snapshot_id"],
        train_sha256=digest,
        training_dataset=str(dataset_dir.resolve()),
        training_sha256=train_digest(source),
        feature_cutoff=str(start),
        validation_cutoff=str(cutoff),
        validation_end_exclusive=str(end),
        training_als=str(als),
        validation_als="validation_als",
        catalog_size=catalog,
        groups=stats,
        stage9_coverage=coverage,
        feature_schema=schema,
        validation_users=recipients.height,
    )
