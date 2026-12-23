import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.pipelines.item_to_item import bind_model_snapshot, train_digest

CANDIDATE_SCHEMA = {
    "customer_id": pl.String,
    "article_id": pl.Int32,
    "rank": pl.Int32,
    "score": pl.Float32,
    "candidate_source": pl.String,
}


def _paths(config: dict[str, Any]) -> tuple[Path, Path]:
    sample = str(config["sample"]["name"])
    paths = config["paths"]
    return (
        PROJECT_ROOT / str(paths["gold_dir"]) / sample / "splits",
        PROJECT_ROOT / str(paths["artifact_dir"]) / sample,
    )


def report(config: dict[str, Any], output: Path, operation: str, stats: dict[str, Any]) -> None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats.update(
        output=str(output), peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024
    )
    root = PROJECT_ROOT / str(config["paths"]["report_dir"])
    root.mkdir(parents=True, exist_ok=True)
    name = f"{config['sample']['name']}_als_{operation}_{output.name}.json"
    (root / name).write_text(json.dumps(stats, indent=2) + "\n")


def train_als(config_path: Path) -> Path:
    config = load_config(config_path)
    splits, artifacts = _paths(config)
    train = splits / "train.parquet"
    digest = train_digest(train)
    settings = ALSSettings(
        **config["als"],
        random_state=config["project"]["random_seed"],
        num_threads=config["resources"]["threads"],
    )
    started = perf_counter()
    model = ALSModel.fit(pl.scan_parquet(train), settings)
    elapsed = perf_counter() - started
    root = artifacts / "als"
    root.mkdir(parents=True, exist_ok=True)
    output = root / uuid4().hex
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "model"
        model.save(stage, digest)
        bind_model_snapshot(train, stage)
        probe = model.users["customer_id"][0]
        expected = model.recommend(probe)
        stats = dict(
            training_seconds=elapsed,
            users=model.users.height,
            items=model.items.height,
            interactions=model.matrix.nnz,
            matrix_shape=list(model.matrix.shape),
            density=model.matrix.nnz / int(np.prod(model.matrix.shape)),
        )
        del model
        actual = ALSModel.load(stage, train).recommend(probe)
        if (
            expected[0] != actual[0]
            or expected[2] != actual[2]
            or not np.allclose(expected[1], actual[1])
        ):
            raise RuntimeError("ALS recommendations changed after reload.")
        stage.rename(output)
    stats["model_bytes"] = sum(p.stat().st_size for p in output.iterdir())
    report(config, output, "train", stats)
    return output


def latency_stats(seconds: list[float]) -> dict[str, float]:
    samples = np.asarray(seconds)
    return {
        "generation_seconds": float(samples.sum()),
        "mean_ms": float(samples.mean() * 1000),
        "p95_ms": float(np.percentile(samples, 95) * 1000),
    }


def generate_candidates(
    config_path: Path,
    model_dir: Path,
    customers: Path | None = None,
    *,
    batch_size: int = 128,
    candidate_k: int | None = None,
) -> Path:
    config = load_config(config_path)
    splits, artifacts = _paths(config)
    model = ALSModel.load(model_dir, splits / "train.parquet")
    k = model.settings.candidate_k if candidate_k is None else candidate_k
    if not 1 <= k <= model.settings.candidate_k or batch_size < 1:
        raise ValueError("Invalid candidate limit or batch size for the saved model.")
    users = (
        pl.scan_parquet(customers or splits / "validation.parquet")
        .select("customer_id")
        .unique()
        .sort("customer_id")
        .collect()
    )
    if users.is_empty():
        raise ValueError("Expected at least one candidate recipient.")
    root = artifacts / "als_candidates"
    root.mkdir(parents=True, exist_ok=True)
    output = root / uuid4().hex
    times: list[float] = []
    total = fallback_users = fallback_items = 0
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / "candidates"
        stage.mkdir()
        for part, batch in enumerate(users.iter_slices(batch_size)):
            rows: list[tuple[str, int, int, float | None, str]] = []
            for customer in batch["customer_id"]:
                start = perf_counter()
                pure, scores, fill = model.recommend(customer)
                pure, scores = pure[:k], scores[:k]
                fill = fill[: k - len(pure)]
                times.append(perf_counter() - start)
                rows.extend(
                    (customer, item, rank, score, "als")
                    for rank, (item, score) in enumerate(zip(pure, scores, strict=True), 1)
                )
                rows.extend(
                    (customer, item, rank, None, "global_popularity")
                    for rank, item in enumerate(fill, len(pure) + 1)
                )
                fallback_users += bool(fill)
                fallback_items += len(fill)
                total += len(pure) + len(fill)
            pl.DataFrame(rows, schema=CANDIDATE_SCHEMA, orient="row").write_parquet(
                stage / f"part-{part:05}.parquet"
            )
        stage.rename(output)
    report(
        config,
        output,
        "generate",
        dict(
            **latency_stats(times),
            users=users.height,
            avg_candidates=total / users.height,
            fallback_user_rate=fallback_users / users.height,
            fallback_items=fallback_items,
            model_dir=str(model_dir),
        ),
    )
    return output
