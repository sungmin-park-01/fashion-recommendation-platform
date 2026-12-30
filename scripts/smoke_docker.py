"""Synthetic container smoke test for CI and local Docker verification.

Builds a tiny standalone v1 bundle (matching tests/unit/conftest.py), mounts it
read-only into the API container, verifies endpoints, non-root execution,
seen-item exclusion, fallback behavior, graceful shutdown, log redaction, and
startup failure on a corrupted bundle.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from datetime import date
from pathlib import Path

import httpx
import lightgbm as lgb
import numpy as np
import polars as pl

from hm_recsys.config import load_config
from hm_recsys.models.hybrid import SOURCES
from hm_recsys.pipelines.build_bundle import export_components, seal
from hm_recsys.serving.bundle import EXTENDED
from hm_recsys.utils.artifacts import train_digest


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_synthetic_bundle(root: Path) -> None:
    config = load_config("configs/base.yaml")
    n = 24
    catalog = pl.DataFrame(
        dict(
            item_idx=list(range(n)),
            article_id=list(range(100, 100 + n)),
            product_code=[i // 2 for i in range(n)],
            product_type_no=[i % 3 for i in range(n)],
        ),
        schema={k: pl.Int32 for k in ("item_idx", "article_id", "product_code", "product_type_no")},
    )
    history = (
        catalog.select("item_idx", "article_id")
        .with_columns(
            (pl.col("item_idx") % 3).alias("user_idx"),
            pl.lit(date(2020, 8, 1)).alias("t_dat"),
            pl.lit(0.25, dtype=pl.Float32).alias("price"),
        )
        .with_columns(pl.col("user_idx").cast(pl.String).alias("customer_id"))
    )
    cutoff = date(2020, 8, 26)
    identity = dict(
        als={**config["als"], "iterations": 2, "factors": 4},
        seed=42,
        threads=1,
        neighbors=config["item_to_item"],
    )
    users, settings = export_components(root, history.lazy(), catalog, cutoff, identity)
    data = np.random.default_rng(42).normal(size=(30, 20))
    train = lgb.Dataset(data, label=[0, 1] * 15, group=[10] * 3, feature_name=list(EXTENDED))
    params = dict(objective="lambdarank", num_threads=1, min_data_in_leaf=1, verbosity=-1)
    lgb.train(params, train, num_boost_round=2).save_model(str(root / "ranker/model.txt"))
    schema = dict(features=list(EXTENDED), dtypes=[str(v) for v in EXTENDED.values()])
    (root / "ranker/feature_schema.json").write_text(json.dumps(schema))
    seal(
        root,
        dict(
            dataset_name="synthetic",
            snapshot_id="synthetic-1",
            source_experiment="E",
            selected_sources=list(SOURCES),
            source_run_id="ci-smoke",
            als_settings=settings,
            item_settings=config["item_to_item"],
            hybrid=config["hybrid"],
            reranking=config["reranking"],
            model_version="synthetic/v1",
            ranker_sha256=train_digest(root / "ranker/model.txt"),
            feature_cutoff=str(cutoff),
            recommendation_as_of=str(cutoff),
            ranking_settings=params,
            training_data_fingerprint={"train": "example", "ranker_label": "example"},
            ranker_training_sha256="example",
        ),
        "v1",
        users,
        n,
    )
    # Ensure non-root container user (uid 10001) can read the mounted bundle.
    for path in [root, *root.rglob("*")]:
        os.chmod(path, 0o755 if path.is_dir() else 0o644)


def _rm_container(name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def run_smoke(image: str) -> None:
    uid = os.getpid()
    good_name = f"hm-recsys-smoke-{uid}"
    bad_name = f"hm-recsys-smoke-bad-{uid}"

    with tempfile.TemporaryDirectory(prefix="hm_smoke_") as tmp_str:
        tmp = Path(tmp_str)
        os.chmod(tmp, 0o755)
        bundle = tmp / "bundle"
        bad_bundle = tmp / "bad_bundle"
        _build_synthetic_bundle(bundle)
        shutil.copytree(bundle, bad_bundle)
        (bad_bundle / "ranker/model.txt").write_text("damaged")
        for path in [bad_bundle, *bad_bundle.rglob("*")]:
            os.chmod(path, 0o755 if path.is_dir() else 0o644)

        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        try:
            subprocess.check_call(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    good_name,
                    "--memory=2g",
                    "-p",
                    f"127.0.0.1:{port}:8000",
                    "-v",
                    f"{bundle.resolve()}:/app/model_bundle:ro",
                    "-e",
                    "MODEL_BUNDLE_DIR=/app/model_bundle",
                    image,
                ],
                stdout=subprocess.DEVNULL,
            )

            # Verify non-root execution and native imports inside the running container.
            runtime_check = subprocess.check_output(
                [
                    "docker",
                    "exec",
                    good_name,
                    "python",
                    "-c",
                    (
                        "import os, sys, lightgbm, implicit, polars, json; "
                        "print(json.dumps({'uid': os.getuid(), 'python': sys.version.split()[0], "
                        "'lightgbm': lightgbm.__version__, 'implicit': implicit.__version__}))"
                    ),
                ],
                text=True,
            ).strip()
            runtime_info = json.loads(runtime_check)
            assert runtime_info["uid"] != 0, f"Container ran as root: {runtime_info}"
            assert runtime_info["python"].startswith("3.11."), runtime_info

            with httpx.Client(base_url=url, timeout=5, trust_env=False) as client:
                deadline = time.perf_counter() + 30
                while True:
                    if time.perf_counter() > deadline:
                        logs = subprocess.check_output(
                            ["docker", "logs", good_name], text=True, stderr=subprocess.STDOUT
                        )
                        raise RuntimeError(f"Container failed to become ready:\n{logs}")
                    try:
                        if client.get("/ready").status_code == 200:
                            break
                    except httpx.TransportError:
                        time.sleep(0.1)

                health = client.get("/health")
                assert health.status_code == 200 and health.json()["status"] == "ok"

                ready = client.get("/ready")
                assert ready.status_code == 200 and ready.json()["model_loaded"] is True
                assert ready.json()["model_version"] == "synthetic/v1"

                info = client.get("/model-info")
                assert info.status_code == 200
                info_json = info.json()
                assert info_json["model_version"] == "synthetic/v1"
                assert info_json["feature_count"] == 20

                known_resp = client.get("/recommendations/0")
                assert known_resp.status_code == 200
                known = known_resp.json()
                assert known["strategy"] == "hybrid" and not known["fallback_used"]
                ids = [int(r["article_id"]) for r in known["recommendations"]]
                assert len(ids) == len(set(ids)) == known["returned_count"]
                assert all(len(r["article_id"]) == 10 for r in known["recommendations"])
                assert all((a - 100) % 3 != 0 for a in ids), "Seen item was not excluded"

                new_resp = client.get("/recommendations/ci-new-user?k=3")
                assert new_resp.status_code == 200
                new_json = new_resp.json()
                assert new_json["strategy"] == "popularity" and new_json["fallback_used"] is True
                assert new_resp.headers.get("X-Request-ID")

                sim_resp = client.get("/similar-items/0000000100?k=10")
                assert sim_resp.status_code == 200
                sim_ids = [r["article_id"] for r in sim_resp.json()["similar_items"]]
                assert sim_ids and len(sim_ids) == len(set(sim_ids))
                assert "0000000100" not in sim_ids

                assert client.get("/similar-items/9999999999").status_code == 404
                assert client.get("/recommendations/x?k=0").status_code == 422
                assert client.get("/recommendations/x?k=11").status_code == 422

                metrics_resp = client.get("/metrics")
                assert metrics_resp.status_code == 200
                assert "text/plain" in metrics_resp.headers.get("content-type", "")
                metrics_text = metrics_resp.text
                for required_metric in (
                    "http_requests_total",
                    "recommendation_requests_total",
                    "recommendation_fallback_total",
                    "recommendation_errors_total",
                    "http_request_duration_seconds_bucket",
                    "recommendation_duration_seconds_bucket",
                    "model_loaded 1.0",
                    "model_load_duration_seconds",
                    "process_resident_memory_bytes",
                    "process_cpu_seconds_total",
                ):
                    assert required_metric in metrics_text, (
                        f"Missing metric in /metrics: {required_metric}"
                    )
                for forbidden in ("ci-new-user", "0000000100"):
                    assert forbidden not in metrics_text, (
                        f"Sensitive identifier leaked in /metrics: {forbidden}"
                    )

            # Verify graceful shutdown and log redaction.
            subprocess.check_call(
                ["docker", "stop", "-t", "15", good_name], stdout=subprocess.DEVNULL
            )
            exit_code = int(
                subprocess.check_output(
                    ["docker", "inspect", "--format", "{{.State.ExitCode}}", good_name], text=True
                ).strip()
            )
            assert exit_code == 0, f"Expected graceful exit code 0, got {exit_code}"
            logs = subprocess.check_output(
                ["docker", "logs", good_name], text=True, stderr=subprocess.STDOUT
            )
            assert "ci-new-user" not in logs, "Customer ID leaked into container logs"
            assert "model_ready version=synthetic/v1" in logs

            # Negative test: corrupt bundle must fail startup with non-zero exit code.
            bad_proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--name",
                    bad_name,
                    "--memory=2g",
                    "-v",
                    f"{bad_bundle.resolve()}:/app/model_bundle:ro",
                    "-e",
                    "MODEL_BUNDLE_DIR=/app/model_bundle",
                    image,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            bad_logs = bad_proc.stdout + bad_proc.stderr
            assert bad_proc.returncode != 0, "Corrupt bundle container exited with 0"
            assert "checksum" in bad_logs.lower(), f"Expected checksum error in logs:\n{bad_logs}"

            print(
                json.dumps(
                    {
                        "status": "passed",
                        "runtime": runtime_info,
                        "graceful_exit_code": exit_code,
                        "corrupt_bundle_exit_code": bad_proc.returncode,
                    }
                )
            )
        finally:
            _rm_container(good_name)
            _rm_container(bad_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    run_smoke(args.image)
