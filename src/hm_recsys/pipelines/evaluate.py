from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.evaluation.metrics import USER_METRICS, eligible_metrics, score_user, summarize
from hm_recsys.models.als import ALSModel
from hm_recsys.models.item_to_item import ItemToItem
from hm_recsys.models.popularity import Popularity
from hm_recsys.pipelines.als import report
from hm_recsys.pipelines.item_to_item import check_model_snapshot, train_digest


def _segment(purchases: int) -> str:
    if purchases == 0:
        return "cold"
    if purchases <= 5:
        return "1-5"
    if purchases <= 20:
        return "6-20"
    return "21+"


def evaluate_popularity(config_path: str | Path) -> Path:
    return evaluate_models(config_path)


def evaluate_models(
    config_path: str | Path, model_dir: Path | None = None, *, als_dir: Path | None = None
) -> Path:
    config = load_config(config_path)
    sample = str(config["sample"]["name"])
    paths = config["paths"]
    splits = PROJECT_ROOT / str(paths["gold_dir"]) / sample / "splits"
    train = pl.scan_parquet(splits / "train.parquet")
    validation = pl.scan_parquet(splits / "validation.parquet")
    item_model = None
    if model_dir is not None:
        check_model_snapshot(splits / "train.parquet", model_dir)
        if (model_dir / "train.sha256").read_text() != train_digest(splits / "train.parquet"):
            raise ValueError("Model was trained on a different train split.")
        item_model = ItemToItem.load(model_dir)
    als = ALSModel.load(als_dir, splits / "train.parquet") if als_dir else None
    model = Popularity.fit(train)

    catalog_items = set(model.global_items)
    targets = validation.group_by("customer_id").agg(pl.col("article_id").unique().alias("target"))
    history = (
        train.join(targets.select("customer_id"), on="customer_id", how="semi")
        .group_by("customer_id")
        .agg(pl.len().alias("purchases"), pl.col("article_id").unique().alias("seen"))
    )
    users = (
        targets.join(history, on="customer_id", how="left")
        .sort("customer_id")
        .collect(engine="streaming")
    )
    if users.is_empty():
        raise ValueError("Validation split is empty.")

    root = PROJECT_ROOT / str(paths["artifact_dir"]) / sample / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    output = root / uuid4().hex
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        for part, batch in enumerate(users.iter_slices(128)):
            rows = []
            for user in batch.iter_rows(named=True):
                seen = set(user["seen"] or [])
                relevant = set(user["target"])
                purchases = user["purchases"] or 0
                rankings = {
                    name: model.recommend(seen, recent=name == "recent")
                    for name in ("global", "recent")
                }
                if item_model is not None:
                    rankings["item_pure"], rankings["item_filled"] = item_model.recommend(seen)
                if als is not None:
                    pure, _, fill = als.recommend(user["customer_id"])
                    rankings.update(als_pure=pure, als_filled=pure + fill)
                for name, ranking in rankings.items():
                    rows.append(
                        {
                            "model": name,
                            "customer_id": user["customer_id"],
                            "train_purchases": purchases,
                            "segment": _segment(purchases),
                            "recommended_count": len(ranking),
                            "top_10": ranking[:10],
                            **score_user(ranking, relevant),
                            **eligible_metrics(
                                ranking, set(ranking[:100]), relevant & catalog_items - seen
                            ),
                        }
                    )

            scores = pl.DataFrame(
                rows,
                schema_overrides={
                    "top_10": pl.List(pl.Int32),
                    **{f"eligible_{k}": pl.Float64 for k in USER_METRICS},
                },
            )
            scores.write_parquet(Path(temporary) / f"part-{part:05}.parquet")
        pl.scan_parquet(Path(temporary) / "part-*.parquet").sink_parquet(stage / "per_user.parquet")
        scores = pl.read_parquet(stage / "per_user.parquet")
        for filename, by_segment in [("overall.csv", False), ("segments.csv", True)]:
            summary = summarize(scores, len(model.global_items), by_segment=by_segment)
            keys = ["model", "segment"] if by_segment else ["model"]
            summary = summary.join(
                scores.group_by(keys).agg(pl.col("^eligible_.*$").mean()), on=keys
            )
            summary.write_csv(stage / filename)
        stage.rename(output)
    if als_dir is not None:
        report(config, output, "evaluate", {"als_dir": str(als_dir), "item_dir": str(model_dir)})
    return output
