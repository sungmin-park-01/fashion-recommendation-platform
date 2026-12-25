from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

import lightgbm as lgb
import numpy as np
import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.models.ranker import fit_ranker, groups, load_booster, matrix, ordered_scores
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.item_to_item import train_digest
from hm_recsys.pipelines.ranker_data import prepare, read_json, write_json
from hm_recsys.pipelines.ranker_evaluation import evaluate
from hm_recsys.pipelines.ranking import FEATURES


def ranker_parameters(config: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    settings = config["ranker"]
    seed = config["project"]["random_seed"]
    params = dict(
        **settings["parameters"],
        random_state=seed,
        n_jobs=config["resources"]["threads"],
        deterministic=True,
        force_col_wise=True,
        device_type="cpu",
        feature_fraction_seed=seed,
        data_random_seed=seed,
        bagging_seed=seed,
        verbosity=-1,
    )
    params.update(override)
    return params


def train_rankers(config_path: Path, dataset_dir: Path | None = None) -> Path:
    config = load_config(config_path)
    name, paths = config["sample"]["name"], config["paths"]
    root: Path = PROJECT_ROOT / paths["artifact_dir"] / name / "ranker"
    root.mkdir(exist_ok=True, parents=True)
    output = root / uuid4().hex
    settings = config["ranker"]
    seed = config["project"]["random_seed"]
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        with ResourceMonitor(settings["memory_hard_limit_gb"]) as monitor:
            train, info = prepare(config, stage, dataset_dir)
            valid = pl.read_parquet(stage / "validation.parquet")
            info.update(
                validation_groups=len(groups(valid)),
                validation_rows=valid.height,
                validation_hit_users=valid.filter(pl.col("target") == 1)["user_idx"].n_unique(),
                validation_sha256=train_digest(stage / "validation.parquet"),
                truth_sha256=train_digest(stage / "truth.parquet"),
            )
            write_json(stage / "data_metadata.json", info)
            resources: dict[str, Any] = {}
            for variant, override in [("baseline", {}), ("compact", settings["compact"])]:
                folder = stage / variant
                folder.mkdir()
                params = ranker_parameters(config, override)
                start = perf_counter()
                ranker, history = fit_ranker(train, valid, params, settings)
                seconds = perf_counter() - start
                best = ranker.best_iteration_
                model = ranker.booster_
                model.save_model(str(folder / "model.txt"), num_iteration=best)
                booster = load_booster(folder / "model.txt")
                probe = valid.head(100)
                before = np.asarray(model.predict(matrix(probe), num_threads=params["n_jobs"]))
                after = np.asarray(booster.predict(matrix(probe), num_threads=params["n_jobs"]))
                if not np.allclose(before, after, atol=1e-9) or not ordered_scores(
                    probe, before
                ).select("article_id").equals(ordered_scores(probe, after).select("article_id")):
                    raise ValueError("Model predictions changed after reload.")
                importance = pl.DataFrame(
                    dict(
                        feature=list(FEATURES),
                        gain=booster.feature_importance("gain"),
                        split=booster.feature_importance("split"),
                    )
                ).sort("gain", descending=True)
                importance.with_columns(
                    (pl.col("gain") / max(importance["gain"].sum(), 1e-12)).alias("normalized_gain")
                ).with_row_index("importance_rank", offset=1).write_csv(
                    folder / "feature_importance.csv"
                )
                write_json(folder / "feature_schema.json", info["feature_schema"])
                write_json(folder / "training_history.json", history)
                resources[variant] = evaluate(booster, stage, folder, config, info["catalog_size"])
                resources[variant].update(
                    training_seconds=seconds, model_bytes=(folder / "model.txt").stat().st_size
                )
                native = {key: values["ndcg@10"][best - 1] for key, values in history.items()}
                write_json(
                    folder / "model_metadata.json",
                    dict(
                        **info,
                        model_type="LGBMRanker",
                        variant=variant,
                        hyperparameters=params,
                        best_iteration=best,
                        best_validation_score=native["validation"],
                        native_ndcg=native,
                        native_train_minus_validation=native["training"] - native["validation"],
                        random_seed=seed,
                        lightgbm_version=lgb.__version__,
                        training_seconds=seconds,
                        peak_rss_bytes=monitor.stats()["peak_rss_bytes"],
                        model_sha256=train_digest(folder / "model.txt"),
                    ),
                )
        resources.update(monitor.stats())
        write_json(stage / "resource_usage.json", resources)
        stage.rename(output)
    reports = PROJECT_ROOT / paths["report_dir"]
    reports.mkdir(exist_ok=True, parents=True)
    write_json(reports / f"{name}_ranker_{output.name}.json", dict(output=str(output), **resources))
    return output


def evaluate_saved(config_path: Path, model_dir: Path) -> Path:
    config = load_config(config_path)
    name, paths = config["sample"]["name"], config["paths"]
    root = model_dir.parent
    info = read_json(model_dir / "model_metadata.json")
    dataset = read_json(root / "data_metadata.json")
    snapshot = read_json(PROJECT_ROOT / paths["manifest_dir"] / f"{name}_snapshot.json")
    if (
        info["dataset"] != name
        or info["snapshot_id"] != snapshot["snapshot_id"]
        or any(info[k] != dataset[k] for k in dataset)
        or read_json(model_dir / "feature_schema.json") != info["feature_schema"]
        or info["train_sha256"]
        != train_digest(PROJECT_ROOT / paths["gold_dir"] / name / "splits/train.parquet")
        or info["validation_sha256"] != train_digest(root / "validation.parquet")
        or info["truth_sha256"] != train_digest(root / "truth.parquet")
        or info["model_sha256"] != train_digest(model_dir / "model.txt")
    ):
        raise ValueError("Incompatible model or evaluation dataset.")
    output = model_dir / f"evaluation-{uuid4().hex}"
    with TemporaryDirectory(dir=model_dir) as tmp:
        stage = Path(tmp) / "results"
        with ResourceMonitor(config["ranker"]["memory_hard_limit_gb"]) as monitor:
            stats = evaluate(
                load_booster(model_dir / "model.txt"), root, stage, config, info["catalog_size"]
            )
        write_json(stage / "resource_usage.json", dict(**stats, **monitor.stats()))
        stage.rename(output)
    return output
