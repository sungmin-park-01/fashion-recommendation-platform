from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import polars as pl
import pytest

from hm_recsys.config import PROJECT_ROOT
from hm_recsys.utils.artifacts import train_digest

prefect = pytest.importorskip("prefect")
mlflow = pytest.importorskip("mlflow")

from mlflow.tracking import MlflowClient  # noqa: E402
from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from hm_recsys.orchestration.training import (  # noqa: E402
    _bundle_report_path,
    _verify_snapshot_files,
    training_flow,
)
from hm_recsys.tracking.mlflow import resolve_mlflow_settings, start_or_resume_run  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _prefect_harness() -> Iterator[None]:
    with prefect_test_harness():
        yield


def _write_fake_run(run_dir: Path) -> None:
    ext = run_dir / "extended"
    ext.mkdir(parents=True, exist_ok=True)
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
    pl.DataFrame([dict(feature="rrf_score", gain=1.0, split=1)]).write_csv(
        ext / "feature_importance.csv"
    )
    (ext / "model_metadata.json").write_text(json.dumps({"best_iteration": 2}))
    (ext / "resource_usage.json").write_text(json.dumps({"training_seconds": 0.12}))
    (run_dir / "resource_usage.json").write_text(json.dumps({"end_to_end_seconds": 0.45}))


def _make_config(tmp_path: Path) -> Path:
    base = (PROJECT_ROOT / "configs/data_small_temporal.yaml").resolve()
    cfg_path = tmp_path / "test_flow.yaml"
    cfg_path.write_text(
        f"extends: {base}\n"
        f"paths:\n"
        f"  report_dir: {tmp_path / 'reports'}\n"
    )
    return cfg_path


def _write_build_report(
    tmp_path: Path, exported: Path, mismatch_users: int = 0
) -> None:
    manifest = json.loads((exported / "manifest.json").read_text())
    report_path = _bundle_report_path(
        {"paths": {"report_dir": str(tmp_path / "reports")}}, manifest
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "parity": {
                    "compared_users": 3,
                    "mismatch_users": mismatch_users,
                    "exact_top10_rate": 1.0 if mismatch_users == 0 else 0.66,
                    "exact_top100_rate": 1.0 if mismatch_users == 0 else 0.66,
                    "max_abs_feature_error": 0.0,
                    "max_abs_prediction_error": 0.0,
                }
            }
        )
    )


def _make_bundle_copy(exported: Path, dest: Path, source_run_id: str) -> Path:
    import shutil

    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(exported, dest)
    manifest = json.loads((dest / "manifest.json").read_text())
    provenance = json.loads((dest / "provenance.json").read_text())
    manifest["source_run_id"] = source_run_id
    provenance["source_run_id"] = source_run_id
    prov_bytes = json.dumps(provenance).encode()
    (dest / "provenance.json").write_bytes(prov_bytes)
    import hashlib

    manifest["files"]["provenance.json"] = {
        "size_bytes": len(prov_bytes),
        "sha256": hashlib.sha256(prov_bytes).hexdigest(),
    }
    manifest["component_bytes"] = sum(v["size_bytes"] for v in manifest["files"].values())
    (dest / "manifest.json").write_text(json.dumps(manifest))
    return dest


def test_training_flow_success(exported: Path, tmp_path: Path) -> None:
    cfg_path = _make_config(tmp_path)
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = str(tmp_path / "artifacts")
    exp_name = f"flow-success-{uuid4().hex[:6]}"
    orig_manifest_sha = train_digest(exported / "manifest.json")

    def fake_train(_cfg: Path, experiment: str) -> Path:
        assert experiment == "B"
        run_dir = tmp_path / "runs" / uuid4().hex
        _write_fake_run(run_dir)
        return run_dir

    def fake_build(_cfg: Path, run_dir: Path, version: str | None = None) -> Path:
        bundle = _make_bundle_copy(exported, tmp_path / "bundles" / run_dir.name, run_dir.name)
        _write_build_report(tmp_path, bundle, mismatch_users=0)
        return bundle

    with (
        patch(
            "hm_recsys.orchestration.training._verify_snapshot_files",
            return_value="synthetic-1",
        ),
        patch("hm_recsys.orchestration.training.run_selected_hybrid", side_effect=fake_train),
        patch("hm_recsys.orchestration.training.build_model_bundle", side_effect=fake_build),
    ):
        state = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
            return_state=True,
        )

    assert state.is_completed()
    result = state.result()
    assert result["status"] == "FINISHED"
    assert result["bundle_verified"] is True
    assert result["model_version"] == "synthetic/v1"
    assert (Path(result["run_dir"]) / "mlflow_tracking.json").exists()

    client = MlflowClient(tracking_uri=db_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    assert run.data.tags["orchestrator"] == "prefect"
    assert run.data.tags["prefect_flow_run_id"]
    assert run.data.tags["model_version"] == "synthetic/v1"
    assert run.data.metrics["ndcg_at_10"] == pytest.approx(0.06)
    assert train_digest(exported / "manifest.json") == orig_manifest_sha


@pytest.mark.parametrize(
    ("config_override", "experiment"),
    [("missing", None), ("valid", "INVALID_EXP")],
)
def test_training_flow_invalid_config(
    tmp_path: Path, config_override: str, experiment: str | None
) -> None:
    cfg_path = tmp_path / "does_not_exist.yaml" if config_override == "missing" else _make_config(
        tmp_path
    )
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = str(tmp_path / "artifacts")
    exp_name = f"flow-invalid-{uuid4().hex[:6]}"

    state = training_flow(
        config_path=str(cfg_path),
        experiment=experiment,
        tracking_uri=db_uri,
        artifact_root=art_dir,
        experiment_name=exp_name,
        return_state=True,
    )
    assert state.is_failed()

    client = MlflowClient(tracking_uri=db_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert runs[0].data.tags["failure_stage"] == "validate_config"


def test_training_flow_training_failure_no_retry(exported: Path, tmp_path: Path) -> None:
    cfg_path = _make_config(tmp_path)
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = str(tmp_path / "artifacts")
    exp_name = f"flow-train-fail-{uuid4().hex[:6]}"
    orig_manifest = train_digest(exported / "manifest.json")
    orig_model = train_digest(exported / "ranker/model.txt")

    with (
        patch(
            "hm_recsys.orchestration.training._verify_snapshot_files",
            return_value="synthetic-1",
        ),
        patch(
            "hm_recsys.orchestration.training.run_selected_hybrid",
            side_effect=RuntimeError("train boom"),
        ) as fake_train,
    ):
        state = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
            return_state=True,
        )

    assert state.is_failed()
    assert fake_train.call_count == 1
    client = MlflowClient(tracking_uri=db_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert runs[0].data.tags["failure_stage"] == "train_selected_hybrid"
    assert train_digest(exported / "manifest.json") == orig_manifest
    assert train_digest(exported / "ranker/model.txt") == orig_model


def test_training_flow_bundle_verification_failure(exported: Path, tmp_path: Path) -> None:
    cfg_path = _make_config(tmp_path)
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = str(tmp_path / "artifacts")
    exp_name = f"flow-verify-fail-{uuid4().hex[:6]}"

    def fake_train(_cfg: Path, experiment: str) -> Path:
        run_dir = tmp_path / "runs" / uuid4().hex
        _write_fake_run(run_dir)
        return run_dir

    def fake_build(_cfg: Path, run_dir: Path, version: str | None = None) -> Path:
        bundle = _make_bundle_copy(exported, tmp_path / "bundles" / run_dir.name, run_dir.name)
        _write_build_report(tmp_path, bundle, mismatch_users=1)
        return bundle

    with (
        patch(
            "hm_recsys.orchestration.training._verify_snapshot_files",
            return_value="synthetic-1",
        ),
        patch("hm_recsys.orchestration.training.run_selected_hybrid", side_effect=fake_train),
        patch("hm_recsys.orchestration.training.build_model_bundle", side_effect=fake_build),
    ):
        state = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
            return_state=True,
        )

    assert state.is_failed()
    client = MlflowClient(tracking_uri=db_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert runs[0].data.tags["failure_stage"] == "verify_bundle"
    assert runs[0].data.tags["bundle_verified"] == "false"


def test_training_flow_mlflow_retry_policy(exported: Path, tmp_path: Path) -> None:
    cfg_path = _make_config(tmp_path)
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = str(tmp_path / "artifacts")
    exp_name = f"flow-retry-{uuid4().hex[:6]}"

    from hm_recsys.orchestration.training import _perform_mlflow_logging

    def fake_train(_cfg: Path, experiment: str) -> Path:
        run_dir = tmp_path / "runs" / uuid4().hex
        _write_fake_run(run_dir)
        return run_dir

    def fake_build(_cfg: Path, run_dir: Path, version: str | None = None) -> Path:
        bundle = _make_bundle_copy(exported, tmp_path / "bundles" / run_dir.name, run_dir.name)
        _write_build_report(tmp_path, bundle, mismatch_users=0)
        return bundle

    attempts = {"transient": 0, "permanent": 0}

    def flaky_log(**kwargs: Any) -> None:
        attempts["transient"] += 1
        if attempts["transient"] == 1:
            raise TimeoutError("transient tracking blip")
        _perform_mlflow_logging(**kwargs)

    with (
        patch(
            "hm_recsys.orchestration.training._verify_snapshot_files",
            return_value="synthetic-1",
        ),
        patch("hm_recsys.orchestration.training.run_selected_hybrid", side_effect=fake_train),
        patch("hm_recsys.orchestration.training.build_model_bundle", side_effect=fake_build),
        patch("hm_recsys.orchestration.training._perform_mlflow_logging", side_effect=flaky_log),
    ):
        state = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
            return_state=True,
        )
    assert state.is_completed()
    assert attempts["transient"] == 2

    def permanent_fail(**kwargs: Any) -> None:
        attempts["permanent"] += 1
        raise ValueError("non-retryable logging error")

    with (
        patch(
            "hm_recsys.orchestration.training._verify_snapshot_files",
            return_value="synthetic-1",
        ),
        patch("hm_recsys.orchestration.training.run_selected_hybrid", side_effect=fake_train),
        patch("hm_recsys.orchestration.training.build_model_bundle", side_effect=fake_build),
        patch(
            "hm_recsys.orchestration.training._perform_mlflow_logging",
            side_effect=permanent_fail,
        ),
    ):
        fail_state = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
            return_state=True,
        )
    assert fail_state.is_failed()
    assert attempts["permanent"] == 1


def test_training_flow_rerun_safety(exported: Path, tmp_path: Path) -> None:
    cfg_path = _make_config(tmp_path)
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = str(tmp_path / "artifacts")
    exp_name = f"flow-rerun-{uuid4().hex[:6]}"
    orig_manifest = train_digest(exported / "manifest.json")

    def fake_train(_cfg: Path, experiment: str) -> Path:
        run_dir = tmp_path / "runs" / uuid4().hex
        _write_fake_run(run_dir)
        return run_dir

    def fake_build(_cfg: Path, run_dir: Path, version: str | None = None) -> Path:
        bundle = _make_bundle_copy(exported, tmp_path / "bundles" / run_dir.name, run_dir.name)
        _write_build_report(tmp_path, bundle, mismatch_users=0)
        return bundle

    with (
        patch(
            "hm_recsys.orchestration.training._verify_snapshot_files",
            return_value="synthetic-1",
        ),
        patch("hm_recsys.orchestration.training.run_selected_hybrid", side_effect=fake_train),
        patch("hm_recsys.orchestration.training.build_model_bundle", side_effect=fake_build),
    ):
        first = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
        )
        first_marker = Path(first["run_dir"]) / "mlflow_tracking.json"
        first_marker_sha = train_digest(first_marker)
        second = training_flow(
            config_path=str(cfg_path),
            tracking_uri=db_uri,
            artifact_root=art_dir,
            experiment_name=exp_name,
        )

    assert first["mlflow_run_id"] != second["mlflow_run_id"]
    assert first["prefect_flow_run_id"] != second["prefect_flow_run_id"]
    assert first["run_dir"] != second["run_dir"]
    assert train_digest(first_marker) == first_marker_sha
    assert train_digest(exported / "manifest.json") == orig_manifest


def test_start_or_resume_run_prevents_duplicates(tmp_path: Path) -> None:
    db_uri = f"sqlite:///{tmp_path / 'resume.db'}"
    art_dir = str(tmp_path / "artifacts")
    settings = resolve_mlflow_settings(
        {}, tracking_uri=db_uri, artifact_root=art_dir, experiment_name="resume-exp"
    )
    _, run1, _ = start_or_resume_run(
        settings, "run-a", {"orchestrator": "prefect"}, prefect_flow_run_id="same-flow-id"
    )
    _, run2, _ = start_or_resume_run(
        settings, "run-b", {"orchestrator": "prefect"}, prefect_flow_run_id="same-flow-id"
    )
    assert run1 == run2


def test_regenerate_refuses_existing_snapshot(tmp_path: Path) -> None:
    silver_dir = tmp_path / "silver"
    (silver_dir / "demo").mkdir(parents=True)
    cfg: dict[str, Any] = {
        "sample": {"name": "demo"},
        "paths": {
            "manifest_dir": str(tmp_path / "manifests"),
            "silver_dir": str(silver_dir),
            "gold_dir": str(tmp_path / "gold"),
        },
    }
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _verify_snapshot_files(cfg, tmp_path / "unused.yaml", "regenerate")
