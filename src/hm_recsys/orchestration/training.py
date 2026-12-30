"""Sequential Prefect flow orchestrating training, evaluation, bundling, and MLflow logging.

Tasks pass only lightweight strings, paths, identifiers, and summary dictionaries so
large DataFrames and model objects are never serialized into Prefect result storage.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from time import perf_counter
from typing import Any

import polars as pl
import psutil  # type: ignore[import-untyped]
from prefect import flow, get_run_logger, tags, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NONE
from prefect.runtime import flow_run as runtime_flow_run

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.data.sample import build_sample_snapshot
from hm_recsys.data.split import build_temporal_splits
from hm_recsys.models.hybrid import EXPERIMENTS
from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.pipelines.build_bundle import build_model_bundle
from hm_recsys.pipelines.hybrid import run_selected_hybrid, validate_hybrid_config
from hm_recsys.pipelines.ranker_data import read_json, write_json
from hm_recsys.serving import ModelBundle
from hm_recsys.tracking.mlflow import (
    EVALUATION_METRICS,
    extract_tracking_payload,
    finish_run,
    git_metadata,
    log_payload_to_run,
    record_failure_to_run,
    resolve_mlflow_settings,
    start_or_resume_run,
)
from hm_recsys.utils.artifacts import snapshot_id as read_snapshot_id
from hm_recsys.utils.artifacts import train_digest

VALID_DATA_MODES = frozenset({"existing", "regenerate"})


class _ChildRssSampler:
    """Sample combined RSS of recursive child processes (e.g. local Prefect server)."""

    def __init__(self, interval_seconds: float = 0.5) -> None:
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._process = psutil.Process()
        self.peak_bytes = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> None:
        try:
            total = sum(child.memory_info().rss for child in self._process.children(recursive=True))
            self.peak_bytes = max(self.peak_bytes, int(total))
        except psutil.Error:
            return

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> _ChildRssSampler:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, (TimeoutError, ConnectionError)) or (
        "database is locked" in str(exc).lower()
    )


def _retry_if_transient(_task: Any, _task_run: Any, state: Any) -> bool:
    result = state.result(raise_on_failure=False)
    return isinstance(result, BaseException) and _is_transient(result)


def _flow_run_name() -> str:
    params = runtime_flow_run.parameters or {}
    stem = Path(str(params.get("config_path", "training"))).stem
    mode = str(params.get("data_mode", "existing"))
    return f"{stem}-{mode}"


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _verify_snapshot_files(cfg: dict[str, Any], config_path: Path, data_mode: str) -> str:
    """Verify existing temporal snapshot integrity or build strictly non-existent outputs."""
    name = str(cfg["sample"]["name"])
    paths = cfg["paths"]
    manifests = _resolve_path(str(paths["manifest_dir"]))
    silver = _resolve_path(str(paths["silver_dir"])) / name
    splits = _resolve_path(str(paths["gold_dir"])) / name / "splits"

    if data_mode == "regenerate":
        if silver.exists() or splits.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing snapshot for '{name}'; use data_mode=existing."
            )
        build_sample_snapshot(config_path, overwrite=False)
        build_temporal_splits(config_path, overwrite=False)

    required = (
        manifests / f"{name}_snapshot.json",
        manifests / f"{name}_temporal_split.json",
        splits / "train.parquet",
        splits / "ranker_label.parquet",
        splits / "validation.parquet",
        silver / "articles.parquet",
        silver / "evaluation_users.parquet",
    )
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required snapshot files: {', '.join(missing)}")

    snap = read_json(manifests / f"{name}_snapshot.json")
    split = read_json(manifests / f"{name}_temporal_split.json")
    disk_snapshot_id = read_snapshot_id(splits)
    if (
        disk_snapshot_id is None
        or disk_snapshot_id != snap["snapshot_id"]
        or split["snapshot_id"] != snap["snapshot_id"]
    ):
        raise ValueError("Snapshot ID mismatch between splits and manifests.")
    if train_digest(silver / "articles.parquet") != snap["sha256"]["articles.parquet"]:
        raise ValueError("Articles catalog checksum mismatch against snapshot manifest.")
    return disk_snapshot_id


def _summarize_evaluation(run_dir: Path) -> dict[str, float]:
    """Read and validate the six required final (reranked) evaluation metrics."""
    overall_path = run_dir / "extended/overall.csv"
    if not overall_path.exists():
        raise FileNotFoundError(f"Evaluation summary not found: {overall_path}")
    overall = pl.read_csv(overall_path)
    reranked = overall.filter(pl.col("model") == "reranked")
    if reranked.height != 1:
        raise ValueError("Expected exactly one 'reranked' row in overall.csv.")
    row = reranked.row(0, named=True)
    summary: dict[str, float] = {}
    for metric in EVALUATION_METRICS:
        value = row.get(metric)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"Missing or non-finite evaluation metric: {metric}")
        summary[metric] = float(value)
    return summary


def _bundle_report_path(cfg: dict[str, Any], manifest: dict[str, Any]) -> Path:
    report_dir = _resolve_path(str(cfg["paths"]["report_dir"]))
    name = manifest["dataset_name"]
    version = manifest["bundle_version"]
    return report_dir / f"bundle_{name}_{version}_build.json"


def _verify_bundle(
    cfg: dict[str, Any], run_dir: Path, bundle_dir: Path, expected_snapshot_id: str
) -> dict[str, Any]:
    """Re-verify bundle integrity and offline-serving parity metadata from build report."""
    bundle = ModelBundle.load(bundle_dir)
    manifest = bundle.manifest
    if manifest["source_run_id"] != run_dir.name:
        raise ValueError("Bundle verification failed: source_run_id mismatch.")
    if manifest["snapshot_id"] != expected_snapshot_id:
        raise ValueError("Bundle verification failed: snapshot_id mismatch.")
    report_path = _bundle_report_path(cfg, manifest)
    if not report_path.exists():
        raise ValueError(f"Bundle verification failed: build report missing at {report_path}")
    parity: dict[str, Any] = read_json(report_path).get("parity", {})
    if (
        int(parity.get("compared_users", 0)) <= 0
        or int(parity.get("mismatch_users", -1)) != 0
        or float(parity.get("exact_top10_rate", 0.0)) != 1.0
        or float(parity.get("exact_top100_rate", 0.0)) != 1.0
    ):
        raise ValueError(f"Bundle verification failed: invalid parity summary {parity}")
    return parity


@task(name="validate-config", cache_policy=NONE, persist_result=False, retries=0)
def validate_config(
    config_path: str, experiment: str | None, data_mode: str
) -> dict[str, str]:
    if data_mode not in VALID_DATA_MODES:
        raise ValueError(f"Unsupported data_mode: {data_mode}")
    cfg = load_config(config_path)
    validate_hybrid_config(cfg)
    selected = experiment or str(cfg["serving"]["experiment"])
    if selected not in EXPERIMENTS:
        raise ValueError(f"Unsupported hybrid experiment: {selected}")
    return {"dataset_name": str(cfg["sample"]["name"]), "experiment": selected}


@task(name="verify-or-prepare-snapshot", cache_policy=NONE, persist_result=False, retries=0)
def verify_or_prepare_snapshot(config_path: str, data_mode: str) -> str:
    cfg = load_config(config_path)
    return _verify_snapshot_files(cfg, Path(config_path), data_mode)


@task(name="train-selected-hybrid", cache_policy=NONE, persist_result=False, retries=0)
def train_selected_hybrid(config_path: str, experiment: str) -> str:
    return str(run_selected_hybrid(Path(config_path), experiment=experiment))


@task(name="evaluate-offline", cache_policy=NONE, persist_result=False, retries=0)
def evaluate_offline(run_dir: str) -> dict[str, float]:
    return _summarize_evaluation(Path(run_dir))


@task(name="build-bundle", cache_policy=NONE, persist_result=False, retries=0)
def build_bundle(config_path: str, run_dir: str, version: str | None) -> str:
    return str(build_model_bundle(Path(config_path), run_dir=Path(run_dir), version=version))


@task(name="verify-bundle", cache_policy=NONE, persist_result=False, retries=0)
def verify_bundle(
    config_path: str, run_dir: str, bundle_dir: str, expected_snapshot_id: str
) -> dict[str, Any]:
    cfg = load_config(config_path)
    return _verify_bundle(cfg, Path(run_dir), Path(bundle_dir), expected_snapshot_id)


def _perform_mlflow_logging(
    config_path: str,
    run_dir: str,
    bundle_dir: str,
    mlflow_run_id: str,
    tracking_uri: str | None,
    artifact_root: str | None,
    experiment_name: str | None,
    resource_stats: dict[str, Any],
    parity_stats: dict[str, Any],
    extra_tags: dict[str, str],
    extra_metrics: dict[str, float],
) -> None:
    import importlib

    cfg = load_config(config_path)
    settings = resolve_mlflow_settings(cfg, tracking_uri, artifact_root, experiment_name)
    mlflow = importlib.import_module("mlflow")
    client = mlflow.tracking.MlflowClient(tracking_uri=settings.tracking_uri)
    payload = extract_tracking_payload(
        cfg,
        Path(run_dir),
        Path(bundle_dir),
        run_mode="fresh_train",
        resource_stats=resource_stats,
        parity_stats=parity_stats,
    )
    log_payload_to_run(
        client,
        mlflow_run_id,
        payload,
        extra_tags=extra_tags,
        extra_metrics=extra_metrics,
    )


@task(
    name="log-to-mlflow",
    cache_policy=NONE,
    persist_result=False,
    retries=2,
    retry_delay_seconds=2,
    retry_condition_fn=_retry_if_transient,
)
def log_to_mlflow(
    config_path: str,
    run_dir: str,
    bundle_dir: str,
    mlflow_run_id: str,
    tracking_uri: str | None,
    artifact_root: str | None,
    experiment_name: str | None,
    resource_stats: dict[str, Any],
    parity_stats: dict[str, Any],
    extra_tags: dict[str, str],
    extra_metrics: dict[str, float],
) -> None:
    _perform_mlflow_logging(
        config_path=config_path,
        run_dir=run_dir,
        bundle_dir=bundle_dir,
        mlflow_run_id=mlflow_run_id,
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
        experiment_name=experiment_name,
        resource_stats=resource_stats,
        parity_stats=parity_stats,
        extra_tags=extra_tags,
        extra_metrics=extra_metrics,
    )


def _summary_markdown(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    lines = [
        "# H&M Training Flow Summary",
        "",
        f"- **Prefect Flow Run ID**: `{result['prefect_flow_run_id']}`",
        f"- **MLflow Run ID**: `{result['mlflow_run_id']}`",
        f"- **Snapshot ID**: `{result['snapshot_id']}`",
        f"- **Model Version**: `{result['model_version']}`",
        f"- **Data Mode**: `{result['data_mode']}`",
        f"- **Status**: `{result['status']}`",
        f"- **Flow Total (s)**: `{result['flow_total_seconds']:.3f}`",
        f"- **Peak RSS (MB)**: `{result['peak_rss_mb']:.3f}`",
        f"- **Child Process Peak RSS (MB)**: `{result['child_process_peak_rss_mb']:.3f}`",
        f"- **Max Swap Increase (MB)**: `{result['max_system_swap_increase_mb']:.3f}`",
        f"- **Parity**: `{result['parity']['compared_users']}` users, "
        f"`{result['parity']['mismatch_users']}` mismatches",
        "",
        "## Offline Metrics (reranked)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        *[f"| `{k}` | `{v:.6f}` |" for k, v in metrics.items()],
    ]
    return "\n".join(lines) + "\n"


def _safe_load_config_for_tracking(config_path: str) -> dict[str, Any]:
    try:
        return load_config(config_path)
    except Exception:
        return {}


@flow(
    name="hm-recsys-training",
    persist_result=False,
    retries=0,
    flow_run_name=_flow_run_name,
)
def training_flow(
    config_path: str = "configs/data_medium_temporal.yaml",
    experiment: str | None = None,
    version: str | None = None,
    data_mode: str = "existing",
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Run the sequential training, evaluation, bundling, and MLflow-tracking flow."""
    logger = get_run_logger()
    flow_started = perf_counter()
    flow_run_id = str(runtime_flow_run.id or "local")
    flow_name = str(runtime_flow_run.name or "hm-recsys-training")

    tracking_cfg = _safe_load_config_for_tracking(config_path)
    settings = resolve_mlflow_settings(tracking_cfg, tracking_uri, artifact_root, experiment_name)
    dataset_label = str(
        tracking_cfg.get("sample", {}).get("name", Path(config_path).stem)
    )
    exp_label = experiment or str(tracking_cfg.get("serving", {}).get("experiment", "unknown"))
    initial_tags = {
        "orchestrator": "prefect",
        "prefect_flow_name": flow_name,
        "dataset_name": dataset_label,
        "source_experiment": exp_label,
        "data_mode": data_mode,
        "run_mode": "fresh_train",
        "serving_deployed": "false",
        **git_metadata(),
    }
    client, mlflow_run_id, artifact_uri = start_or_resume_run(
        settings,
        run_name=f"{dataset_label}-{exp_label}-prefect",
        tags=initial_tags,
        prefect_flow_run_id=flow_run_id,
    )
    logger.info("Started MLflow run %s for Prefect flow run %s", mlflow_run_id, flow_run_id)

    stage = "validate_config"
    stage_durations: dict[str, float] = {}
    peak_rss: int | None = None
    child_peak_rss = 0
    bundle_dir: str | None = None
    bundle_verified = False

    def _run_stage(name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal stage
        stage = name
        t0 = perf_counter()
        value = fn(*args, **kwargs)
        stage_durations[name] = perf_counter() - t0
        return value

    try:
        validated = _run_stage(
            "validate_config", validate_config, config_path, experiment, data_mode
        )
        selected_exp = validated["experiment"]

        with ResourceMonitor() as monitor, _ChildRssSampler() as child_sampler:
            snap_id = _run_stage(
                "verify_or_prepare_snapshot", verify_or_prepare_snapshot, config_path, data_mode
            )
            run_dir = _run_stage(
                "train_selected_hybrid", train_selected_hybrid, config_path, selected_exp
            )
            metrics = _run_stage("evaluate_offline", evaluate_offline, run_dir)
            bundle_dir = _run_stage("build_bundle", build_bundle, config_path, run_dir, version)
            parity = _run_stage(
                "verify_bundle", verify_bundle, config_path, run_dir, bundle_dir, snap_id
            )
            bundle_verified = True

        resource_stats = {
            **monitor.stats(),
            "bundle_build_seconds": stage_durations["build_bundle"],
        }
        peak_rss = int(resource_stats["peak_rss_bytes"])
        child_peak_rss = child_sampler.peak_bytes
        flow_total_seconds = perf_counter() - flow_started
        extra_tags = {
            "orchestrator": "prefect",
            "prefect_flow_run_id": flow_run_id,
            "prefect_flow_name": flow_name,
            "data_mode": data_mode,
            "bundle_verified": "true",
        }
        extra_metrics = {
            **{f"flow_{k}_seconds": float(v) for k, v in stage_durations.items()},
            "flow_total_seconds": float(flow_total_seconds),
            "child_process_peak_rss_mb": float(child_peak_rss) / 1_000_000,
        }
        _run_stage(
            "log_to_mlflow",
            log_to_mlflow,
            config_path=config_path,
            run_dir=run_dir,
            bundle_dir=bundle_dir,
            mlflow_run_id=mlflow_run_id,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            experiment_name=experiment_name,
            resource_stats=resource_stats,
            parity_stats=parity,
            extra_tags=extra_tags,
            extra_metrics=extra_metrics,
        )
        # Recompute final total including MLflow logging duration.
        flow_total_seconds = perf_counter() - flow_started
        finish_run(client, mlflow_run_id)

        manifest = read_json(Path(bundle_dir) / "manifest.json")
        result = {
            "status": "FINISHED",
            "orchestrator": "prefect",
            "prefect_flow_run_id": flow_run_id,
            "mlflow_run_id": mlflow_run_id,
            "artifact_uri": artifact_uri,
            "tracking_uri": settings.tracking_uri,
            "dataset_name": manifest["dataset_name"],
            "snapshot_id": snap_id,
            "data_mode": data_mode,
            "model_version": manifest["model_version"],
            "source_run_id": manifest["source_run_id"],
            "run_dir": run_dir,
            "bundle_dir": bundle_dir,
            "bundle_verified": bundle_verified,
            "metrics": metrics,
            "parity": parity,
            "stage_durations_seconds": stage_durations,
            "flow_total_seconds": flow_total_seconds,
            "peak_rss_mb": float(peak_rss) / 1_000_000,
            "child_process_peak_rss_mb": float(child_peak_rss) / 1_000_000,
            "max_system_swap_increase_mb": float(
                resource_stats["max_system_swap_increase_bytes"]
            )
            / 1_000_000,
        }
        write_json(Path(run_dir) / "mlflow_tracking.json", result)
        create_markdown_artifact(
            key="training-summary",
            markdown=_summary_markdown(result),
            description=f"Training flow summary for {manifest['model_version']}",
        )
        return result
    except Exception as exc:
        extra_fail_tags = {
            "bundle_verified": "true" if bundle_verified else "false",
        }
        if bundle_dir is not None:
            extra_fail_tags["candidate_bundle_dir"] = bundle_dir
        record_failure_to_run(
            client,
            mlflow_run_id,
            exc,
            stage=stage,
            peak_rss_bytes=peak_rss,
            extra_tags=extra_fail_tags,
        )
        create_markdown_artifact(
            key="training-failure",
            markdown=(
                f"# H&M Training Flow Failed\n\n"
                f"- **Prefect Flow Run ID**: `{flow_run_id}`\n"
                f"- **MLflow Run ID**: `{mlflow_run_id}`\n"
                f"- **Stage**: `{stage}`\n"
                f"- **Error Type**: `{type(exc).__name__}`\n"
                f"- **Message**: `{str(exc)[:500]}`\n"
            ),
            description=f"Failure at stage {stage}",
        )
        raise


def run_training_flow(
    config_path: Path | str = Path("configs/data_medium_temporal.yaml"),
    experiment: str | None = None,
    version: str | None = None,
    data_mode: str = "existing",
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Run the training flow with standard project tags."""
    cfg_str = str(config_path)
    with tags("hm-recsys", "training", Path(cfg_str).stem):
        result: dict[str, Any] = training_flow(
            config_path=cfg_str,
            experiment=experiment,
            version=version,
            data_mode=data_mode,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            experiment_name=experiment_name,
        )
        return result
