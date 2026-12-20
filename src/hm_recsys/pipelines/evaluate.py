from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.evaluation.metrics import score_user, summarize
from hm_recsys.models.popularity import Popularity


def _segment(purchases: int) -> str:
    if purchases == 0:
        return "cold"
    if purchases <= 5:
        return "1-5"
    if purchases <= 20:
        return "6-20"
    return "21+"


def evaluate_popularity(config_path: str | Path) -> Path:
    config = load_config(config_path)
    sample = str(config["sample"]["name"])
    paths = config["paths"]
    splits = PROJECT_ROOT / str(paths["gold_dir"]) / sample / "splits"
    train = pl.scan_parquet(splits / "train.parquet")
    validation = pl.scan_parquet(splits / "validation.parquet")
    model = Popularity.fit(train)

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

    rows = []
    for user in users.iter_rows(named=True):
        seen = set(user["seen"] or [])
        relevant = set(user["target"])
        purchases = user["purchases"] or 0
        for name in ("global", "recent"):
            ranking = model.recommend(seen, recent=name == "recent")
            rows.append(
                {
                    "model": name,
                    "customer_id": user["customer_id"],
                    "train_purchases": purchases,
                    "segment": _segment(purchases),
                    "recommended_count": len(ranking),
                    "top_10": ranking[:10],
                    **score_user(ranking, relevant),
                }
            )

    scores = pl.DataFrame(rows, schema_overrides={"top_10": pl.List(pl.Int32)})
    root = PROJECT_ROOT / str(paths["artifact_dir"]) / sample / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    output = root / uuid4().hex
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        scores.write_parquet(stage / "per_user.parquet")
        for filename, by_segment in [("overall.csv", False), ("segments.csv", True)]:
            summary = summarize(scores, len(model.global_items), by_segment=by_segment)
            summary.write_csv(stage / filename)
        stage.rename(output)
    return output
