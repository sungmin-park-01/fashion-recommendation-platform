from __future__ import annotations

import platform
import re
import shutil
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version as library_version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
from scipy.sparse import save_npz  # type: ignore[import-untyped]

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.models.hybrid import EXPERIMENTS
from hm_recsys.models.item_to_item import ItemSettings, ItemToItem
from hm_recsys.models.popularity import Popularity
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.bundle_parity import compare_reference
from hm_recsys.pipelines.ranker_data import read_json, validate_period, write_json
from hm_recsys.pipelines.ranking import feature_tables
from hm_recsys.serving.bundle import COMPONENTS, EXTENDED, ModelBundle
from hm_recsys.utils.artifacts import snapshot_id, train_digest


def export_components(
    folder: Path,
    history: pl.LazyFrame,
    catalog: pl.DataFrame,
    cutoff: date,
    identity: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    if history.filter((pl.col("t_dat") >= cutoff).fill_null(True)).limit(1).collect().height:
        raise ValueError("Export history crosses feature cutoff.")
    for component in COMPONENTS:
        (folder / component).parent.mkdir(parents=True, exist_ok=True)
    mapped = history.filter(pl.col("item_idx").is_not_null())
    settings = ALSSettings(
        **identity["als"], random_state=identity["seed"], num_threads=identity["threads"]
    )
    als = ALSModel.fit(mapped, settings)
    neighbors = ItemToItem.fit(mapped, ItemSettings(**identity["neighbors"]))
    items = catalog.select("item_idx", "article_id").sort("item_idx")
    if not items.equals(als.items) or not items.equals(neighbors.mapping):
        raise ValueError("ALS, neighbor and frozen catalog mappings disagree.")
    als.solver.save(str(folder / "als/als.npz"))
    save_npz(folder / "als/interactions.npz", als.matrix)
    save_npz(folder / "item_to_item/neighbors.npz", neighbors.neighbors)
    pl.DataFrame({"article_id": als.global_items}, schema={"article_id": pl.Int32}).write_parquet(
        folder / "popularity/global.parquet"
    )
    recent_history = mapped.filter(pl.col("t_dat") >= cutoff - timedelta(days=28))
    recent = (
        Popularity.fit(recent_history).global_items
        if recent_history.limit(1).collect().height
        else []
    )
    pl.DataFrame({"article_id": recent}, schema={"article_id": pl.Int32}).write_parquet(
        folder / "popularity/recent.parquet"
    )
    users, features = feature_tables(
        history, catalog.lazy().select("article_id", "product_type_no"), cutoff, [7, 28]
    )
    user_table = (
        users.join(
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
    user_table.write_parquet(folder / "features/users.parquet")
    catalog.lazy().join(
        features.filter(pl.col("item_idx").is_not_null()).drop("product_type_no"),
        on="item_idx",
        validate="1:1",
    ).sort("item_idx").sink_parquet(folder / "features/catalog.parquet")
    return user_table.height, asdict(settings)


def seal(folder: Path, provenance: dict[str, Any], version: str, users: int, items: int) -> None:
    write_json(folder / "provenance.json", provenance)
    files = {
        name: dict(size_bytes=(folder / name).stat().st_size, sha256=train_digest(folder / name))
        for name in COMPONENTS
    }
    write_json(
        folder / "manifest.json",
        dict(
            **provenance,
            bundle_version=version,
            bundle_schema_version=1,
            creation_timestamp_utc=datetime.now(UTC).isoformat(),
            user_count=users,
            item_count=items,
            feature_count=len(EXTENDED),
            feature_names=list(EXTENDED),
            feature_dtypes=[str(v) for v in EXTENDED.values()],
            python_version=platform.python_version(),
            libraries={
                k: library_version(k) for k in ["numpy", "scipy", "polars", "implicit", "lightgbm"]
            },
            component_bytes=sum(v["size_bytes"] for v in files.values()),
            files=files,
        ),
    )


def build_model_bundle(
    config_path: Path, run_dir: Path | None = None, version: str | None = None
) -> Path:
    cfg = load_config(config_path)
    name = cfg["sample"]["name"]
    paths = cfg["paths"]
    artifacts: Path = PROJECT_ROOT / paths["artifact_dir"]
    run = (
        artifacts / name / "hybrid" / cfg["serving"]["source_run_id"]
        if run_dir is None
        else run_dir
    )
    if run.resolve().parent != (artifacts / name / "hybrid").resolve():
        raise ValueError("Source run must belong to the configured temporal dataset.")
    version = version or f"v1-{run.name}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError("Invalid bundle version.")
    parent: Path = artifacts / "model_bundle" / name
    output = parent / version
    if output.exists():
        raise FileExistsError(f"Bundle version already exists: {version}")
    exp = cfg["serving"]["experiment"]
    original = read_json(run / "experiment_config.json")
    config = original["config"]
    selected = read_json(run / "extended/experiment_config.json")
    ranker = read_json(run / "extended/model_metadata.json")
    identity = read_json(run / "validation/cache.json")
    manifests = PROJECT_ROOT / paths["manifest_dir"]
    snap = read_json(manifests / f"{name}_snapshot.json")
    split = read_json(manifests / f"{name}_temporal_split.json")
    splits = PROJECT_ROOT / paths["gold_dir"] / name / "splits"
    silver = PROJECT_ROOT / paths["silver_dir"] / name
    cutoff = date.fromisoformat(identity["cutoff"])
    if (
        config["sample"]["name"] != name
        or identity != original["periods"]["validation"]["identity"]
        or identity["period"] != "validation"
        or identity["snapshot_id"] != snapshot_id(splits)
        or snap["snapshot_id"] != identity["snapshot_id"]
        or split["snapshot_id"] != snap["snapshot_id"]
        or selected["snapshot_id"] != snap["snapshot_id"]
        or identity["cutoff"] != split["boundaries"]["validation_start"]
        or identity["cutoff"] != snap["split_dates"]["validation_start"]
        or ranker["dataset"] != exp
        or selected["sources"] != list(EXPERIMENTS[exp])
        or selected["feature_count"] != 20
        or read_json(run / "resource_usage.json")["selected_hybrid"] != exp
        or selected["hybrid"] != config["hybrid"]
        or identity["source_k"] != config["hybrid"]["source_k"]
        or ranker["model_sha256"] != train_digest(run / "extended/model.txt")
        or identity["als"] != config["als"]
        or identity["neighbors"] != config["item_to_item"]
        or train_digest(silver / "articles.parquet") != snap["sha256"]["articles.parquet"]
    ):
        raise ValueError("Incompatible source run, model, catalog or temporal metadata.")
    frames = []
    label_start = date.fromisoformat(split["boundaries"]["label_start"])
    for key, lo, hi in [("train", None, label_start), ("ranker_label", label_start, cutoff)]:
        path = splits / f"{key}.parquet"
        if train_digest(path) != identity["history"][key]:
            raise ValueError("History fingerprint mismatch.")
        frame = pl.scan_parquet(path)
        validate_period(frame, lo, hi, split["splits"][key]["rows"])
        frames.append(frame)
    catalog = pl.read_parquet(
        silver / "articles.parquet",
        columns=["item_idx", "article_id", "product_code", "product_type_no"],
    )
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        with ResourceMonitor() as monitor:
            stage = Path(tmp) / "bundle"
            users, settings = export_components(stage, pl.concat(frames), catalog, cutoff, identity)
            for file in ("model.txt", "feature_schema.json"):
                shutil.copyfile(run / "extended" / file, stage / "ranker" / file)
            provenance = dict(
                dataset_name=name,
                snapshot_id=snap["snapshot_id"],
                source_run_id=run.name,
                source_experiment=exp,
                model_version=f"{name}/{version}",
                feature_cutoff=str(cutoff),
                recommendation_as_of=str(cutoff),
                training_data_fingerprint=identity["history"],
                ranker_training_sha256=ranker["training_sha256"],
                ranker_sha256=ranker["model_sha256"],
                selected_sources=selected["sources"],
                als_settings=settings,
                item_settings=identity["neighbors"],
                hybrid=selected["hybrid"],
                ranking_settings=ranker["parameters"],
                reranking=config["reranking"],
            )
            seal(stage, provenance, version, users, catalog.height)
            parity = compare_reference(
                ModelBundle.load(stage), run, silver / "evaluation_users.parquet"
            )
            stats = dict(
                **monitor.stats(),
                parity=parity,
                total_bytes=sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()),
            )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    reports = PROJECT_ROOT / paths["report_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / f"bundle_{name}_{version}_build.json", stats)
    return output
