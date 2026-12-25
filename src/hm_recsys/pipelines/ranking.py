import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.als import generate_candidates, train_als
from hm_recsys.pipelines.item_to_item import snapshot_id, train_digest

FEATURES: dict[str, type[pl.DataType]] = {
    "user_purchase_count": pl.Int32,
    "user_recent_7d_count": pl.Int32,
    "user_recent_28d_count": pl.Int32,
    "user_unique_item_count": pl.Int32,
    "user_average_price": pl.Float32,
    "days_since_last_purchase": pl.Int32,
    "item_recent_7d_popularity": pl.Int32,
    "item_recent_28d_popularity": pl.Int32,
    "item_average_price": pl.Float32,
    "category_match": pl.Int8,
    "price_difference": pl.Float32,
    "als_score": pl.Float32,
    "als_rank": pl.Int16,
}
KEYS = ["user_idx", "item_idx"]
NULL_POLICY = {
    "user_average_price": "Mean of known train prices; null if none.",
    "item_average_price": "Mean of known train prices; null if none.",
    "price_difference": "Null if either mean price is missing.",
    "als_score": "Null exactly for popularity fallback.",
}
ORDER = ["user_idx", "als_rank", "item_idx"]


def count(frame: pl.LazyFrame) -> int:
    return int(frame.select(pl.len()).collect(engine="streaming").item())


def checked_mapping(
    silver: Path,
    raw: str,
    idx: str,
    pairs: pl.LazyFrame,
    *,
    evaluation_users: bool = False,
    allow_unmapped: bool = False,
) -> pl.LazyFrame:
    filename = "evaluation_users" if evaluation_users else f"{idx.split('_')[0]}_mapping"
    mapping = pl.read_parquet(silver / f"{filename}.parquet").select(
        raw, pl.col(idx).cast(pl.Int32)
    )
    if any(s.null_count() or s.n_unique() != mapping.height for s in mapping):
        raise ValueError(f"Invalid Silver mapping for {raw}.")
    refs = (
        pairs.select(raw, idx)
        .unique()
        .join(mapping.lazy().rename({idx: "_expected"}), on=raw, how="left")
    )
    invalid = pl.col(idx).ne_missing(pl.col("_expected"))
    if not allow_unmapped:
        invalid |= pl.col("_expected").is_null()
    if count(refs.filter(invalid)):
        raise ValueError(f"Split IDs disagree with Silver mapping for {raw}.")
    return mapping.lazy()


def feature_tables(
    train: pl.LazyFrame, articles: pl.LazyFrame, cutoff: date, windows: list[int]
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    history = train.filter(pl.col("t_dat") < cutoff)
    category = pl.col("product_type_no")
    recent = [(pl.col("t_dat") >= cutoff - timedelta(days=d)).sum() for d in windows]
    users = (
        history.join(articles, on="article_id", how="left", validate="m:1")
        .group_by("user_idx")
        .agg(
            pl.len().alias("user_purchase_count"),
            *(
                expr.alias(f"user_recent_{d}d_count")
                for d, expr in zip(windows, recent, strict=True)
            ),
            pl.col("article_id").n_unique().alias("user_unique_item_count"),
            pl.col("price").mean().alias("user_average_price"),
            (pl.lit(cutoff) - pl.col("t_dat").max())
            .dt.total_days()
            .alias("days_since_last_purchase"),
            category.drop_nulls().mode().min().alias("favorite"),
        )
    )
    items = (
        history.group_by("item_idx", "article_id")
        .agg(
            *(
                expr.alias(f"item_recent_{d}d_popularity")
                for d, expr in zip(windows, recent, strict=True)
            ),
            pl.col("price").mean().alias("item_average_price"),
        )
        .join(articles, on="article_id", how="left", validate="m:1")
        .drop("article_id")
    )
    return users.collect(engine="streaming").lazy(), items.collect(engine="streaming").lazy()


def ranking_rows(
    candidates: pl.LazyFrame,
    users: pl.LazyFrame,
    items: pl.LazyFrame,
    labels: pl.LazyFrame,
    features: list[str],
    source_code: pl.Expr | None = None,
) -> pl.LazyFrame:
    if source_code is None:
        source_code = pl.col("candidate_source").replace_strict(
            {"als": 0, "global_popularity": 1}, return_dtype=pl.Int8
        )
    match = pl.col("favorite") == pl.col("product_type_no")
    return (
        candidates.join(users, on="user_idx", how="left")
        .join(items, on="item_idx", how="left")
        .with_columns(
            match.is_null().alias("missing_category"),
            match.fill_null(False).alias("category_match"),
            (pl.col("user_average_price") - pl.col("item_average_price"))
            .abs()
            .alias("price_difference"),
            pl.col("score").alias("als_score"),
            pl.col("rank").alias("als_rank"),
            source_code.alias("candidate_source"),
        )
        .join(labels.with_columns(pl.lit(1, dtype=pl.Int8).alias("target")), on=KEYS, how="left")
        .select(
            *KEYS,
            *(pl.col(f).cast(FEATURES[f]) for f in features),
            "candidate_source",
            pl.col("target").fill_null(0),
            "missing_category",
        )
    )


def quality(
    rows: pl.LazyFrame, candidate_rows: int, k: int, label_count: int, history: pl.LazyFrame
) -> dict[str, Any]:
    groups = (
        rows.group_by("user_idx")
        .agg(
            pl.len().alias("n"),
            pl.col("target").sum().alias("p"),
            pl.col("item_idx").n_unique().alias("items"),
            pl.col("als_rank").n_unique().alias("ranks"),
            pl.col("als_rank").min().alias("first"),
            pl.col("als_rank").max().alias("last"),
        )
        .collect(engine="streaming")
    )
    n, p = groups["n"], groups["p"]
    total, positive = int(n.sum()), int(p.sum())
    if total != candidate_rows or total > 2_000_000 or groups.height > 20_000:
        raise ValueError("Ranking join cardinality or size limit violated.")
    if not 0 < positive < total:
        raise ValueError("Ranking dataset needs both target classes.")
    if (
        (n > k)
        | (groups["items"] != n)
        | (groups["ranks"] != n)
        | (groups["first"] != 1)
        | (groups["last"] != n)
    ).any():
        raise ValueError("Duplicate items, noncontiguous ranks or too many candidates.")
    if count(rows.select(KEYS).join(history.select(KEYS).unique(), on=KEYS, how="semi")):
        raise ValueError("Seen items in ranking candidates.")
    nulls = rows.select(pl.all().null_count()).collect().row(0, named=True)
    if any(v for col, v in nulls.items() if col not in NULL_POLICY):
        raise ValueError(f"Unexpected nulls: {nulls}")
    floats = rows.collect_schema().names()
    bad = [~pl.col(f).is_finite().fill_null(True) for f in floats if FEATURES.get(f) == pl.Float32]
    if "als_score" in floats:
        bad.append(pl.col("als_score").is_null() != (pl.col("candidate_source") == 1))
    if bad and count(rows.filter(pl.any_horizontal(bad))):
        raise ValueError("Invalid floating point feature or score source.")
    return dict(
        ranking_rows=total,
        users=groups.height,
        items=rows.select(pl.col("item_idx").n_unique()).collect().item(),
        positive_rows=positive,
        negative_rows=total - positive,
        positive_ratio=positive / total,
        users_with_positive=int((p > 0).sum()),
        users_without_positive=int((p == 0).sum()),
        users_with_both=int(((p > 0) & (p < n)).sum()),
        mean_candidates=n.mean(),
        mean_positives=p.mean(),
        missed_label_pairs=label_count - positive,
        max_candidates=n.max(),
        null_counts=nulls,
    )


def build_ranking_dataset(config_path: Path, model_dir: Path | None = None) -> Path:
    config = load_config(config_path)
    name, paths, settings = config["sample"]["name"], config["paths"], config["ranking"]
    root: Path = PROJECT_ROOT / paths["gold_dir"] / name
    silver = PROJECT_ROOT / paths["silver_dir"] / name
    manifests = PROJECT_ROOT / paths["manifest_dir"]
    train_path = root / "splits/train.parquet"
    train = pl.scan_parquet(train_path)
    label = pl.scan_parquet(root / "splits/ranker_label.parquet")
    manifest = json.loads((manifests / f"{name}_temporal_split.json").read_text())
    snapshot = json.loads((manifests / f"{name}_snapshot.json").read_text())
    if "split_dates" in snapshot and (
        snapshot_id(train_path.parent) != snapshot["snapshot_id"]
        or manifest.get("snapshot_id") != snapshot["snapshot_id"]
    ):
        raise ValueError("Split and snapshot mismatch.")
    cutoff, end = (
        date.fromisoformat(manifest["boundaries"][key])
        for key in ("label_start", "validation_start")
    )
    features, k, windows = settings["features"], settings["candidate_k"], settings["recent_windows"]
    if (
        not 1 <= k <= 100
        or windows != [7, 28]
        or not set(features) <= FEATURES.keys()
        or len(set(features)) != len(features)
        or "als_rank" not in features
    ):
        raise ValueError("Invalid ranking settings.")
    output = root / "ranking" / uuid4().hex
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        path = stage / "ranking_dataset.parquet"
        with ResourceMonitor() as monitor:
            for frame, key, allowed in (
                (train, "train", pl.col("t_dat") < cutoff),
                (label, "ranker_label", pl.col("t_dat").is_between(cutoff, end, closed="left")),
            ):
                if count(frame) != manifest["splits"][key]["rows"] or count(
                    frame.filter(~allowed.fill_null(False))
                ):
                    raise ValueError(f"Invalid {key} split dates or row count.")
            recipients = train.select("customer_id").unique()
            if count(recipients) > 20_000:
                raise ValueError("Train recipients exceed the 20,000-user limit.")
            refs = pl.concat([train, label])
            temporal = "split_dates" in snapshot
            user_map = checked_mapping(
                silver, "customer_id", "user_idx", refs, evaluation_users=temporal
            )
            item_map = checked_mapping(
                silver, "article_id", "item_idx", refs, allow_unmapped=temporal
            )
            digest = train_digest(train_path)
            if model_dir is None:
                models = PROJECT_ROOT / paths["artifact_dir"] / name / "als"
                model_dir = next(
                    (
                        p.parent
                        for p in sorted(models.glob("*/train.sha256"))
                        if p.read_text() == digest
                        and snapshot_id(p.parent) == snapshot_id(train_path.parent)
                        and json.loads((p.parent / "model.json").read_text())["settings"][
                            "candidate_k"
                        ]
                        >= k
                    ),
                    None,
                )
            model_dir = model_dir or train_als(config_path)
            candidate_dir = generate_candidates(
                config_path,
                model_dir,
                customers=train_path,
                batch_size=settings["batch_size"],
                candidate_k=k,
            )
            candidates = pl.scan_parquet(candidate_dir / "part-*.parquet")
            mapped = (
                candidates.join(user_map, on="customer_id", how="left")
                .join(item_map, on="article_id", how="left")
                .drop("customer_id", "article_id")
            )
            articles = pl.scan_parquet(silver / "articles.parquet").select(
                "article_id", "product_type_no"
            )
            users, items = feature_tables(train, articles, cutoff, windows)
            labels = label.select(KEYS).unique()
            enriched = ranking_rows(mapped, users, items, labels, features)
            intermediate = Path(tmp) / "enriched.parquet"
            enriched.sort(ORDER).sink_parquet(intermediate, engine="streaming")
            ordered = pl.scan_parquet(intermediate)
            missing = ordered.select(pl.col("missing_category").sum()).collect().item()
            ordered.drop("missing_category").sink_parquet(path)
            stats = quality(
                pl.scan_parquet(path),
                count(candidates),
                k,
                count(label.select("customer_id", "article_id").unique()),
                train,
            )
            if train_digest(train_path) != digest:
                raise ValueError("Train split changed during ranking generation.")
        schema = {f: str(t) for f, t in pl.read_parquet_schema(path).items()}
        feature_schema = dict(
            features=features, feature_dtypes={f: schema[f] for f in features}, columns=schema
        )
        meta = dict(
            dataset=name,
            snapshot_id=snapshot["snapshot_id"],
            feature_cutoff=str(cutoff),
            label_start=str(cutoff),
            label_end_exclusive=str(end),
            train_sha256=digest,
            als_model=str(model_dir),
            candidate_path=str(candidate_dir),
            candidate_source={"als": 0, "global_popularity": 1},
            ranking_settings=settings,
            missing_category_rows=missing,
            missing_category_policy="Unknown matches are 0.",
            missing_policy=NULL_POLICY,
            date_policy="Reject null dates.",
            zero_count_policy="Empty recent windows count as zero.",
            parquet_bytes=path.stat().st_size,
            **feature_schema,
            **stats,
            **monitor.stats(),
        )
        for filename, data in [
            ("feature_schema.json", feature_schema),
            ("ranking_metadata.json", meta),
        ]:
            (stage / filename).write_text(json.dumps(data, indent=2) + "\n")
        stage.rename(output)
    reports = PROJECT_ROOT / paths["report_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / f"{name}_ranking_{output.name}.json"
    with TemporaryDirectory(dir=reports) as temp:
        staged = Path(temp) / "report.json"
        staged.write_text(json.dumps(dict(output=str(output), **meta), indent=2) + "\n")
        staged.rename(report_path)
    return output
