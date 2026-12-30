"""Local SQLite-backed MLflow experiment tracking for H&M recommendation runs.

The ``mlflow`` package is imported lazily so the API runtime and CI environments
without the ``mlops`` dependency group never require MLflow.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.build_bundle import build_model_bundle
from hm_recsys.pipelines.hybrid import run_selected_hybrid
from hm_recsys.pipelines.ranker_data import read_json, write_json
from hm_recsys.serving import ModelBundle

FORBIDDEN_ARTIFACT_NAMES = frozenset(
    {
        "users.parquet",
        "interactions.npz",
        "per_user.parquet",
        "validation_predictions.parquet",
        "reranked_recommendations.parquet",
        "truth.parquet",
        "labels.parquet",
        "validation.parquet",
        "ranking_dataset.parquet",
        "sources.parquet",
        "candidates.parquet",
        "train.parquet",
        "ranker_label.parquet",
        "test.parquet",
        "transactions.parquet",
        "transactions_train.csv",
        "customers.csv",
        "evaluation_users.parquet",
    }
)

EVALUATION_METRICS = (
    "recall_at_100",
    "recall_at_10",
    "ndcg_at_10",
    "hit_rate_at_10",
    "coverage_at_10",
    "diversity_at_10",
)


@dataclass(frozen=True)
class MLflowSettings:
    tracking_uri: str
    artifact_uri: str
    experiment_name: str


@dataclass(frozen=True)
class TrackingPayload:
    tags: dict[str, str]
    params: dict[str, str | int | float | bool]
    metrics: dict[str, float]
    artifacts: list[tuple[Path, str]]
    experiment_config: dict[str, Any]


def _load_mlflow() -> Any:
    return importlib.import_module("mlflow")


def resolve_mlflow_settings(
    cfg: dict[str, Any],
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str | None = None,
) -> MLflowSettings:
    """Resolve MLflow storage URIs: explicit arg > env var > YAML config."""
    defaults = cfg.get("mlflow", {})
    raw_uri = (
        tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or str(defaults.get("tracking_uri", "sqlite:///mlflow/mlflow.db"))
    )
    raw_artifacts = (
        artifact_root
        or os.environ.get("MLFLOW_ARTIFACT_ROOT")
        or str(defaults.get("artifact_root", "mlflow/artifacts"))
    )
    name = (
        experiment_name
        or os.environ.get("MLFLOW_EXPERIMENT_NAME")
        or str(defaults.get("experiment_name", "hm-recsys-hybrid"))
    )
    if raw_uri.startswith("sqlite:///") and not raw_uri.startswith("sqlite:////"):
        rel = raw_uri.removeprefix("sqlite:///")
        db_path = (PROJECT_ROOT / rel).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_uri = f"sqlite:///{db_path}"
    else:
        resolved_uri = raw_uri

    if "://" in raw_artifacts:
        resolved_artifact_uri = raw_artifacts
    else:
        artifact_path = Path(raw_artifacts)
        if not artifact_path.is_absolute():
            artifact_path = PROJECT_ROOT / artifact_path
        artifact_path = artifact_path.resolve()
        artifact_path.mkdir(parents=True, exist_ok=True)
        resolved_artifact_uri = artifact_path.as_uri()

    return MLflowSettings(
        tracking_uri=resolved_uri,
        artifact_uri=resolved_artifact_uri,
        experiment_name=name,
    )


def _ensure_experiment(mlflow: Any, settings: MLflowSettings) -> str:
    mlflow.set_tracking_uri(settings.tracking_uri)
    existing = mlflow.get_experiment_by_name(settings.experiment_name)
    if existing is not None:
        return str(existing.experiment_id)
    return str(
        mlflow.create_experiment(
            settings.experiment_name,
            artifact_location=settings.artifact_uri,
        )
    )


def git_metadata() -> dict[str, str]:
    """Read current Git commit hash and dirty status with safe fallback."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"git_commit": commit, "git_dirty": "true" if dirty else "false"}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def _flatten_params(prefix: str, data: dict[str, Any]) -> dict[str, str | int | float | bool]:
    flattened: dict[str, str | int | float | bool] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_params(full_key, value))
        elif isinstance(value, (list, tuple)):
            flattened[full_key] = ",".join(str(item) for item in value)
        elif isinstance(value, (str, int, float, bool)):
            flattened[full_key] = value
        elif value is None:
            flattened[full_key] = "null"
        else:
            flattened[full_key] = str(value)
    return flattened


def validate_artifact_safety(artifacts: list[tuple[Path, str]]) -> None:
    """Reject raw data, validation ground truth, and customer-ID-bearing artifacts."""
    for path, _ in artifacts:
        if path.name in FORBIDDEN_ARTIFACT_NAMES or path.suffix.lower() == ".parquet":
            raise ValueError(f"Refusing to log sensitive or forbidden artifact: {path.name}")


def _dataset_scale(dataset_name: str) -> str:
    lower = dataset_name.lower()
    if "small" in lower:
        return "small"
    if "medium" in lower:
        return "medium"
    if "final" in lower:
        return "final"
    return dataset_name


def _read_split_boundaries(cfg: dict[str, Any], dataset_name: str) -> tuple[str, str]:
    manifest_path = (
        PROJECT_ROOT / cfg["paths"]["manifest_dir"] / f"{dataset_name}_temporal_split.json"
    )
    if not manifest_path.exists():
        return "unknown", "unknown"
    boundaries = read_json(manifest_path).get("boundaries", {})
    label_cutoff = str(boundaries.get("label_start", "unknown"))
    val_start = boundaries.get("validation_start", "unknown")
    val_end = boundaries.get("test_start", "unknown")
    return label_cutoff, f"{val_start}..{val_end}"


def _extract_metrics(
    overall_csv: Path,
    parity_stats: dict[str, Any] | None,
    resource_stats: dict[str, Any] | None,
    run_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if overall_csv.exists():
        overall = pl.read_csv(overall_csv)
        for row in overall.iter_rows(named=True):
            stage = str(row["model"])
            for metric_name in EVALUATION_METRICS:
                value = row.get(metric_name)
                if value is None:
                    continue
                float_val = float(value)
                if stage == "reranked":
                    metrics[metric_name] = float_val
                else:
                    metrics[f"{stage}_{metric_name}"] = float_val
    if parity_stats:
        for key in (
            "compared_users",
            "mismatch_users",
            "exact_top10_rate",
            "exact_top100_rate",
            "max_abs_feature_error",
            "max_abs_prediction_error",
        ):
            if key in parity_stats and parity_stats[key] is not None:
                metrics[f"parity_{key}"] = float(parity_stats[key])

    ext_usage_path = run_dir / "extended/resource_usage.json"
    if ext_usage_path.exists():
        ext_usage = read_json(ext_usage_path)
        for key in ("training_seconds", "fusion_seconds", "feature_seconds"):
            if key in ext_usage and ext_usage[key] is not None:
                metrics[key] = float(ext_usage[key])
        if "peak_rss_bytes" in ext_usage and not (
            resource_stats and "peak_rss_bytes" in resource_stats
        ):
            metrics["peak_rss_mb"] = float(ext_usage["peak_rss_bytes"]) / 1_000_000

    run_usage_path = run_dir / "resource_usage.json"
    if run_usage_path.exists():
        run_usage = read_json(run_usage_path)
        if "end_to_end_seconds" in run_usage:
            metrics["training_pipeline_seconds"] = float(run_usage["end_to_end_seconds"])

    if resource_stats:
        for src, dst in (
            ("elapsed_seconds", "total_elapsed_seconds"),
            ("bundle_build_seconds", "bundle_build_seconds"),
            ("peak_rss_bytes", "peak_rss_mb"),
            ("max_system_swap_increase_bytes", "max_system_swap_increase_mb"),
        ):
            if src in resource_stats and resource_stats[src] is not None:
                val = float(resource_stats[src])
                metrics[dst] = val / 1_000_000 if dst.endswith("_mb") else val

    if "component_bytes" in manifest:
        metrics["bundle_component_mb"] = float(manifest["component_bytes"]) / 1_000_000
    return metrics


def extract_tracking_payload(
    cfg: dict[str, Any],
    run_dir: Path,
    bundle_dir: Path,
    run_mode: str,
    resource_stats: dict[str, Any] | None = None,
    parity_stats: dict[str, Any] | None = None,
) -> TrackingPayload:
    """Build MLflow tags, params, metrics, and safe artifact list from real outputs."""
    manifest = read_json(bundle_dir / "manifest.json")
    dataset_name = str(manifest["dataset_name"])
    label_cutoff, validation_period = _read_split_boundaries(cfg, dataset_name)
    git_info = git_metadata()

    model_meta_path = run_dir / "extended/model_metadata.json"
    model_meta = read_json(model_meta_path) if model_meta_path.exists() else {}
    best_iteration = model_meta.get("best_iteration")

    tags = {
        "dataset_name": dataset_name,
        "dataset_scale": _dataset_scale(dataset_name),
        "snapshot_id": str(manifest["snapshot_id"]),
        "training_cutoff": str(manifest["feature_cutoff"]),
        "train_label_cutoff": label_cutoff,
        "validation_period": validation_period,
        "model_version": str(manifest["model_version"]),
        "bundle_version": str(manifest["bundle_version"]),
        "source_run_id": str(manifest["source_run_id"]),
        "source_experiment": str(manifest["source_experiment"]),
        "run_mode": run_mode,
        "serving_deployed": "false",
        "bundle_ranker_sha256": str(manifest["ranker_sha256"]),
        "random_seed": str(manifest["als_settings"]["random_state"]),
        **git_info,
    }

    params: dict[str, str | int | float | bool] = {
        "dataset.name": dataset_name,
        "dataset.scale": _dataset_scale(dataset_name),
        "dataset.user_count": int(manifest["user_count"]),
        "dataset.item_count": int(manifest["item_count"]),
        "model.version": str(manifest["model_version"]),
        "model.source_run_id": str(manifest["source_run_id"]),
        "model.source_experiment": str(manifest["source_experiment"]),
        "model.selected_sources": ",".join(manifest["selected_sources"]),
        "ranking.feature_count": int(manifest["feature_count"]),
        "random_seed": int(manifest["als_settings"]["random_state"]),
    }
    params.update(_flatten_params("als", manifest["als_settings"]))
    params.update(_flatten_params("item_to_item", manifest["item_settings"]))
    params.update(_flatten_params("hybrid", manifest["hybrid"]))
    params.update(_flatten_params("lgbm", manifest["ranking_settings"]))
    if best_iteration is not None:
        params["lgbm.best_iteration"] = int(best_iteration)
    params.update(_flatten_params("reranking", manifest["reranking"]))

    metrics = _extract_metrics(
        run_dir / "extended/overall.csv",
        parity_stats,
        resource_stats,
        run_dir,
        manifest,
    )

    artifacts: list[tuple[Path, str]] = [
        (bundle_dir / "als/als.npz", "models/als"),
        (bundle_dir / "item_to_item/neighbors.npz", "models/item_to_item"),
        (bundle_dir / "ranker/model.txt", "models/ranker"),
        (bundle_dir / "ranker/feature_schema.json", "models/ranker"),
        (bundle_dir / "manifest.json", "bundle"),
        (bundle_dir / "provenance.json", "bundle"),
    ]
    for name in ("overall.csv", "segments.csv", "feature_importance.csv"):
        candidate = run_dir / "extended" / name
        if candidate.exists():
            artifacts.append((candidate, "evaluation"))
    validate_artifact_safety(artifacts)

    experiment_config = {
        "dataset_name": dataset_name,
        "snapshot_id": manifest["snapshot_id"],
        "training_cutoff": manifest["feature_cutoff"],
        "train_label_cutoff": label_cutoff,
        "validation_period": validation_period,
        "model_version": manifest["model_version"],
        "source_run_id": manifest["source_run_id"],
        "source_experiment": manifest["source_experiment"],
        "selected_sources": manifest["selected_sources"],
        "run_mode": run_mode,
        "git": git_info,
        "config": cfg,
    }
    return TrackingPayload(
        tags=tags,
        params=params,
        metrics=metrics,
        artifacts=artifacts,
        experiment_config=experiment_config,
    )


def _log_payload(mlflow: Any, payload: TrackingPayload) -> None:
    mlflow.set_tags(payload.tags)
    mlflow.log_params(payload.params)
    mlflow.log_metrics(payload.metrics)
    validate_artifact_safety(payload.artifacts)
    for path, subdir in payload.artifacts:
        mlflow.log_artifact(str(path), artifact_path=subdir)
    with TemporaryDirectory() as tmp:
        config_file = Path(tmp) / "experiment_config.json"
        config_file.write_text(json.dumps(payload.experiment_config, indent=2) + "\n")
        mlflow.log_artifact(str(config_file), artifact_path="metadata")


def _record_failure(mlflow: Any, exc: BaseException, peak_rss_bytes: int | None = None) -> None:
    message = str(exc)[:500]
    mlflow.set_tags(
        {
            "run_status": "FAILED",
            "failure_type": type(exc).__name__,
            "failure_message": message,
        }
    )
    if peak_rss_bytes is not None:
        mlflow.log_metric("peak_rss_mb", float(peak_rss_bytes) / 1_000_000)


def start_or_resume_run(
    settings: MLflowSettings,
    run_name: str,
    tags: dict[str, str],
    prefect_flow_run_id: str,
) -> tuple[Any, str, str]:
    """Create an MLflow run or reuse the existing run for a Prefect flow run ID."""
    mlflow = _load_mlflow()
    exp_id = _ensure_experiment(mlflow, settings)
    client = mlflow.tracking.MlflowClient(tracking_uri=settings.tracking_uri)
    safe_flow_id = prefect_flow_run_id.replace("'", "")
    existing = client.search_runs(
        experiment_ids=[exp_id],
        filter_string=f"tags.prefect_flow_run_id = '{safe_flow_id}'",
        max_results=1,
    )
    if existing:
        run = existing[0]
        return client, str(run.info.run_id), str(run.info.artifact_uri)
    run_tags = {**tags, "prefect_flow_run_id": prefect_flow_run_id}
    created = client.create_run(experiment_id=exp_id, run_name=run_name, tags=run_tags)
    return client, str(created.info.run_id), str(created.info.artifact_uri)


def log_payload_to_run(
    client: Any,
    run_id: str,
    payload: TrackingPayload,
    extra_tags: dict[str, str] | None = None,
    extra_metrics: dict[str, float] | None = None,
) -> None:
    """Log validated tags, params, metrics, and allowlisted artifacts by explicit run ID."""
    import time

    validate_artifact_safety(payload.artifacts)
    entities = importlib.import_module("mlflow.entities")
    now_ms = int(time.time() * 1000)

    merged_tags = {**payload.tags, **(extra_tags or {})}
    merged_metrics = {**payload.metrics, **(extra_metrics or {})}
    tag_items = [entities.RunTag(str(k), str(v)) for k, v in merged_tags.items()]
    param_items = [entities.Param(str(k), str(v)) for k, v in payload.params.items()]
    metric_items = [
        entities.Metric(str(k), float(v), now_ms, 0) for k, v in merged_metrics.items()
    ]

    for start in range(0, max(len(tag_items), 1), 100):
        chunk = tag_items[start : start + 100]
        if chunk:
            client.log_batch(run_id, tags=chunk)
    for start in range(0, max(len(param_items), 1), 100):
        chunk = param_items[start : start + 100]
        if chunk:
            client.log_batch(run_id, params=chunk)
    for start in range(0, max(len(metric_items), 1), 1000):
        chunk = metric_items[start : start + 1000]
        if chunk:
            client.log_batch(run_id, metrics=chunk)

    for path, subdir in payload.artifacts:
        client.log_artifact(run_id, str(path), artifact_path=subdir)
    with TemporaryDirectory() as tmp:
        config_file = Path(tmp) / "experiment_config.json"
        config_file.write_text(json.dumps(payload.experiment_config, indent=2) + "\n")
        client.log_artifact(run_id, str(config_file), artifact_path="metadata")


def record_failure_to_run(
    client: Any,
    run_id: str,
    exc: BaseException,
    stage: str,
    peak_rss_bytes: int | None = None,
    extra_tags: dict[str, str] | None = None,
) -> None:
    """Record failure metadata and terminate the explicit MLflow run as FAILED."""
    tags = {
        "run_status": "FAILED",
        "failure_stage": stage,
        "failure_type": type(exc).__name__,
        "failure_message": str(exc)[:500],
        **(extra_tags or {}),
    }
    for key, value in tags.items():
        client.set_tag(run_id, str(key), str(value))
    if peak_rss_bytes is not None:
        client.log_metric(run_id, "peak_rss_mb", float(peak_rss_bytes) / 1_000_000)
    client.set_terminated(run_id, status="FAILED")


def finish_run(client: Any, run_id: str) -> None:
    """Terminate the explicit MLflow run as FINISHED."""
    client.set_tag(run_id, "run_status", "FINISHED")
    client.set_terminated(run_id, status="FINISHED")


def _default_paths(
    cfg: dict[str, Any], run_dir: Path | None, bundle_dir: Path | None
) -> tuple[Path, Path]:
    if run_dir is not None and bundle_dir is not None:
        return run_dir, bundle_dir
    name = str(cfg["sample"]["name"])
    artifacts_root: Path = PROJECT_ROOT / cfg["paths"]["artifact_dir"]
    run_id = str(cfg["serving"]["source_run_id"])
    resolved_run = run_dir or (artifacts_root / name / "hybrid" / run_id)
    resolved_bundle = bundle_dir or (artifacts_root / "model_bundle" / name / f"v1-{run_id}")
    return resolved_run, resolved_bundle


def track_existing_run(
    config_path: Path,
    run_dir: Path | None = None,
    bundle_dir: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Log an already-built Stage 10.2/11 run and bundle as ``imported_existing``."""
    cfg = load_config(config_path)
    settings = resolve_mlflow_settings(cfg, tracking_uri, artifact_root, experiment_name)
    resolved_run, resolved_bundle = _default_paths(cfg, run_dir, bundle_dir)
    mlflow = _load_mlflow()
    exp_id = _ensure_experiment(mlflow, settings)
    git_info = git_metadata()
    dataset_label = str(cfg.get("sample", {}).get("name", "dataset"))
    with mlflow.start_run(
        experiment_id=exp_id,
        run_name=f"{dataset_label}-imported-{resolved_run.name[:8]}",
        tags={"run_mode": "imported_existing", "serving_deployed": "false", **git_info},
    ) as active:
        run_id = str(active.info.run_id)
        artifact_uri = str(active.info.artifact_uri)
        try:
            bundle = ModelBundle.load(resolved_bundle)
            name = bundle.manifest["dataset_name"]
            version = bundle.manifest["bundle_version"]
            build_report = (
                PROJECT_ROOT
                / cfg["paths"]["report_dir"]
                / f"bundle_{name}_{version}_build.json"
            )
            parity_stats = read_json(build_report).get("parity") if build_report.exists() else None
            payload = extract_tracking_payload(
                cfg,
                resolved_run,
                resolved_bundle,
                run_mode="imported_existing",
                parity_stats=parity_stats,
            )
            _log_payload(mlflow, payload)
            mlflow.end_run(status="FINISHED")
            return {
                "mlflow_run_id": run_id,
                "model_version": bundle.manifest["model_version"],
                "source_run_id": bundle.manifest["source_run_id"],
                "run_mode": "imported_existing",
                "status": "FINISHED",
                "tracking_uri": settings.tracking_uri,
                "artifact_uri": artifact_uri,
            }
        except Exception as exc:
            _record_failure(mlflow, exc)
            mlflow.end_run(status="FAILED")
            raise


def run_tracked_training(
    config_path: Path,
    experiment: str | None = None,
    version: str | None = None,
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Run fresh hybrid training, build a new candidate bundle, and track in MLflow."""
    cfg = load_config(config_path)
    settings = resolve_mlflow_settings(cfg, tracking_uri, artifact_root, experiment_name)
    mlflow = _load_mlflow()
    exp_id = _ensure_experiment(mlflow, settings)
    git_info = git_metadata()
    dataset_name = str(cfg["sample"]["name"])
    selected_exp = experiment or str(cfg["serving"]["experiment"])
    peak_rss: int | None = None
    with mlflow.start_run(
        experiment_id=exp_id,
        run_name=f"{dataset_name}-{selected_exp}-fresh",
        tags={
            "dataset_name": dataset_name,
            "dataset_scale": _dataset_scale(dataset_name),
            "source_experiment": selected_exp,
            "run_mode": "fresh_train",
            "serving_deployed": "false",
            **git_info,
        },
    ) as active:
        mlflow_run_id = str(active.info.run_id)
        artifact_uri = str(active.info.artifact_uri)
        try:
            with ResourceMonitor() as monitor:
                run_dir = run_selected_hybrid(config_path, experiment=selected_exp)
                bundle_began = perf_counter()
                bundle_dir = build_model_bundle(config_path, run_dir=run_dir, version=version)
                bundle_build_seconds = perf_counter() - bundle_began
            resource_stats = {
                **monitor.stats(),
                "bundle_build_seconds": bundle_build_seconds,
            }
            peak_rss = int(resource_stats["peak_rss_bytes"])
            manifest = read_json(bundle_dir / "manifest.json")
            build_report = (
                PROJECT_ROOT
                / cfg["paths"]["report_dir"]
                / f"bundle_{manifest['dataset_name']}_{manifest['bundle_version']}_build.json"
            )
            parity_stats = read_json(build_report).get("parity") if build_report.exists() else None
            payload = extract_tracking_payload(
                cfg,
                run_dir,
                bundle_dir,
                run_mode="fresh_train",
                resource_stats=resource_stats,
                parity_stats=parity_stats,
            )
            _log_payload(mlflow, payload)
            result = {
                "mlflow_run_id": mlflow_run_id,
                "model_version": manifest["model_version"],
                "source_run_id": manifest["source_run_id"],
                "run_dir": str(run_dir),
                "bundle_dir": str(bundle_dir),
                "run_mode": "fresh_train",
                "status": "FINISHED",
                "tracking_uri": settings.tracking_uri,
                "artifact_uri": artifact_uri,
            }
            # Store run-to-bundle mapping outside the immutable sealed bundle.
            write_json(run_dir / "mlflow_tracking.json", result)
            mlflow.end_run(status="FINISHED")
            return result
        except Exception as exc:
            _record_failure(mlflow, exc, peak_rss_bytes=peak_rss)
            mlflow.end_run(status="FAILED")
            raise
