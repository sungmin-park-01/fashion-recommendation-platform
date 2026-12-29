import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.tracking.mlflow import (
    extract_tracking_payload,
    resolve_mlflow_settings,
    run_tracked_training,
    track_existing_run,
    validate_artifact_safety,
)
from hm_recsys.utils.artifacts import train_digest


def _write_fake_run(run_dir: Path) -> None:
    ext = run_dir / "extended"
    ext.mkdir(parents=True)
    pl.DataFrame(
        [
            dict(
                model="retrieval",
                users=3,
                recall_at_100=0.20,
                recall_at_10=0.05,
                ndcg_at_10=0.04,
                hit_rate_at_10=0.10,
                coverage_at_10=0.30,
                diversity_at_10=0.80,
            ),
            dict(
                model="lightgbm",
                users=3,
                recall_at_100=0.20,
                recall_at_10=0.06,
                ndcg_at_10=0.05,
                hit_rate_at_10=0.11,
                coverage_at_10=0.32,
                diversity_at_10=0.82,
            ),
            dict(
                model="reranked",
                users=3,
                recall_at_100=0.20,
                recall_at_10=0.07,
                ndcg_at_10=0.06,
                hit_rate_at_10=0.12,
                coverage_at_10=0.35,
                diversity_at_10=0.90,
            ),
        ]
    ).write_csv(ext / "overall.csv")
    pl.DataFrame(
        [dict(feature="rrf_score", gain=1.0, split=1)]
    ).write_csv(ext / "feature_importance.csv")
    (ext / "model_metadata.json").write_text(json.dumps({"best_iteration": 2}))
    (ext / "resource_usage.json").write_text(json.dumps({"training_seconds": 0.12}))
    (run_dir / "resource_usage.json").write_text(json.dumps({"end_to_end_seconds": 0.45}))


def test_resolve_mlflow_settings_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config("configs/base.yaml")
    default = resolve_mlflow_settings(cfg)
    expected_db = (PROJECT_ROOT / "mlflow/mlflow.db").resolve()
    assert default.tracking_uri == f"sqlite:///{expected_db}"
    assert default.experiment_name == "hm-recsys-hybrid"

    env_db = tmp_path / "env.db"
    env_art = tmp_path / "env_artifacts"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{env_db}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(env_art))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "env-exp")
    from_env = resolve_mlflow_settings(cfg)
    assert from_env.tracking_uri == f"sqlite:///{env_db}"
    assert from_env.artifact_uri == env_art.resolve().as_uri()
    assert from_env.experiment_name == "env-exp"

    arg_db = tmp_path / "arg.db"
    arg_art = tmp_path / "arg_artifacts"
    from_arg = resolve_mlflow_settings(
        cfg,
        tracking_uri=f"sqlite:///{arg_db}",
        artifact_root=str(arg_art),
        experiment_name="arg-exp",
    )
    assert from_arg.tracking_uri == f"sqlite:///{arg_db}"
    assert from_arg.artifact_uri == arg_art.resolve().as_uri()
    assert from_arg.experiment_name == "arg-exp"


@pytest.mark.parametrize(
    "name",
    [
        "users.parquet",
        "interactions.npz",
        "per_user.parquet",
        "validation_predictions.parquet",
        "reranked_recommendations.parquet",
        "truth.parquet",
        "labels.parquet",
        "test.parquet",
        "transactions_train.csv",
        "customers.csv",
        "evaluation_users.parquet",
    ],
)
def test_validate_artifact_safety_blocks_sensitive_files(name: str) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        validate_artifact_safety([(Path(name), "bad")])


def test_extract_tracking_payload_from_synthetic_bundle(exported: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_fake_run(run_dir)
    cfg = load_config("configs/base.yaml")
    payload = extract_tracking_payload(
        cfg,
        run_dir,
        exported,
        run_mode="fresh_train",
        resource_stats={
            "elapsed_seconds": 1.25,
            "bundle_build_seconds": 0.35,
            "peak_rss_bytes": 120_000_000,
            "max_system_swap_increase_bytes": 0,
        },
        parity_stats={"compared_users": 3, "mismatch_users": 0, "exact_top10_rate": 1.0},
    )
    assert payload.tags["model_version"] == "synthetic/v1"
    assert payload.tags["snapshot_id"] == "synthetic-1"
    assert payload.tags["run_mode"] == "fresh_train"
    assert payload.tags["serving_deployed"] == "false"
    assert payload.params["als.factors"] == 4
    assert payload.params["als.iterations"] == 2
    assert payload.params["ranking.feature_count"] == 20
    assert payload.params["lgbm.best_iteration"] == 2
    assert payload.metrics["recall_at_100"] == pytest.approx(0.20)
    assert payload.metrics["ndcg_at_10"] == pytest.approx(0.06)
    assert payload.metrics["diversity_at_10"] == pytest.approx(0.90)
    assert payload.metrics["retrieval_ndcg_at_10"] == pytest.approx(0.04)
    assert payload.metrics["peak_rss_mb"] == pytest.approx(120.0)
    assert payload.metrics["parity_compared_users"] == pytest.approx(3.0)
    artifact_names = {p.name for p, _ in payload.artifacts}
    assert {"als.npz", "neighbors.npz", "model.txt", "manifest.json", "overall.csv"} <= (
        artifact_names
    )
    assert "users.parquet" not in artifact_names
    assert "interactions.npz" not in artifact_names


class _FakeRunInfo:
    def __init__(self, run_id: str, artifact_uri: str) -> None:
        self.run_id = run_id
        self.artifact_uri = artifact_uri


class _FakeRun:
    def __init__(self, run_id: str, artifact_uri: str) -> None:
        self.info = _FakeRunInfo(run_id, artifact_uri)

    def __enter__(self) -> "_FakeRun":
        return self

    def __exit__(self, *_: Any) -> None:
        return None


class _FakeMLflow:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.statuses: list[str] = []

    def set_tracking_uri(self, uri: str) -> None:
        return None

    def get_experiment_by_name(self, name: str) -> Any:
        return type("Exp", (), {"experiment_id": "1"})()

    def start_run(self, **kwargs: Any) -> _FakeRun:
        self.tags.update(kwargs.get("tags", {}))
        return _FakeRun("fake-run-1", "file:///tmp/fake")

    def set_tags(self, tags: dict[str, str]) -> None:
        self.tags.update(tags)

    def log_metric(self, key: str, value: float) -> None:
        return None

    def end_run(self, status: str) -> None:
        self.statuses.append(status)


def test_tracked_training_failure_preserves_existing_bundle(exported: Path, tmp_path: Path) -> None:
    manifest_before = train_digest(exported / "manifest.json")
    model_before = train_digest(exported / "ranker/model.txt")
    fake = _FakeMLflow()
    with (
        patch("hm_recsys.tracking.mlflow._load_mlflow", return_value=fake),
        patch("hm_recsys.tracking.mlflow.run_selected_hybrid", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        run_tracked_training(
            Path("configs/data_small_temporal.yaml"),
            tracking_uri=f"sqlite:///{tmp_path / 'fake.db'}",
            artifact_root=str(tmp_path / "artifacts"),
        )
    assert fake.statuses == ["FAILED"]
    assert fake.tags["run_status"] == "FAILED"
    assert fake.tags["failure_type"] == "RuntimeError"
    assert train_digest(exported / "manifest.json") == manifest_before
    assert train_digest(exported / "ranker/model.txt") == model_before


def test_sqlite_mlflow_roundtrip_and_failure_status(exported: Path, tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    db = tmp_path / "mlflow.db"
    artifacts = tmp_path / "artifacts"
    run_dir = tmp_path / "run"
    _write_fake_run(run_dir)
    uri = f"sqlite:///{db}"

    summary = track_existing_run(
        Path("configs/base.yaml"),
        run_dir=run_dir,
        bundle_dir=exported,
        tracking_uri=uri,
        artifact_root=str(artifacts),
        experiment_name="unit-test-exp",
    )
    assert summary["status"] == "FINISHED"
    assert summary["run_mode"] == "imported_existing"
    assert summary["model_version"] == "synthetic/v1"

    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(summary["mlflow_run_id"])
    assert run.info.status == "FINISHED"
    assert run.data.tags["snapshot_id"] == "synthetic-1"
    assert run.data.tags["run_mode"] == "imported_existing"
    assert run.data.params["als.factors"] == "4"
    assert run.data.metrics["ndcg_at_10"] == pytest.approx(0.06)

    logged_files: set[str] = set()
    stack = [""]
    while stack:
        prefix = stack.pop()
        for entry in client.list_artifacts(summary["mlflow_run_id"], prefix or None):
            if entry.is_dir:
                stack.append(entry.path)
            else:
                logged_files.add(Path(entry.path).name)
    assert {"als.npz", "neighbors.npz", "model.txt", "manifest.json", "overall.csv"} <= (
        logged_files
    )
    assert "users.parquet" not in logged_files
    assert "interactions.npz" not in logged_files

    with pytest.raises(ValueError, match="Unsupported hybrid experiment"):
        run_tracked_training(
            Path("configs/data_small_temporal.yaml"),
            experiment="INVALID_EXP",
            tracking_uri=uri,
            artifact_root=str(artifacts),
            experiment_name="unit-test-exp",
        )
    exp = client.get_experiment_by_name("unit-test-exp")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id], filter_string="attributes.status = 'FAILED'")
    assert len(runs) == 1
    assert runs[0].data.tags["failure_type"] == "ValueError"
    assert mlflow.get_tracking_uri() == uri
