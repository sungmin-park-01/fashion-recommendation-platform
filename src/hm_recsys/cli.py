from pathlib import Path
from typing import Annotated

import typer

from hm_recsys.config import load_config

app = typer.Typer(
    no_args_is_help=True,
    help="H&M recommendation system utilities",
)


@app.callback()
def main() -> None:
    """H&M recommendation system command-line tools."""


@app.command()
def check(config: Path = Path("configs/data_small.yaml")) -> None:
    """Validate the environment, configuration, and expected raw-data names."""
    loaded = load_config(config)
    raw_dir = Path(loaded["paths"]["raw_dir"])
    expected = ["articles.csv", "customers.csv", "transactions_train.csv"]

    typer.echo(f"Config: {config}")
    typer.echo(f"Sample users: {loaded['sample']['users']}")
    typer.echo(f"Candidate K: {loaded['ranking']['candidates_per_user']}")
    typer.echo("Raw data files:")
    for filename in expected:
        state = "FOUND" if (raw_dir / filename).exists() else "MISSING"
        typer.echo(f"  [{state}] {raw_dir / filename}")


@app.command()
def ingest(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="YAML configuration path.",
        ),
    ] = Path("configs/base.yaml"),
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Replace existing Bronze Parquet files.",
        ),
    ] = False,
) -> None:
    """Convert raw H&M CSV files into typed Bronze Parquet files."""
    from hm_recsys.data.ingest import ingest_raw_csvs

    manifest_path = ingest_raw_csvs(config, overwrite=overwrite)
    typer.echo(f"Bronze ingest completed: {manifest_path}")


@app.command("sample")
def sample_command(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Sampling configuration path.",
        ),
    ] = Path("configs/data_small.yaml"),
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Replace an existing sampled snapshot.",
        ),
    ] = False,
) -> None:
    """Create a deterministic sampled dataset from Bronze Parquet files."""
    from hm_recsys.data.sample import build_sample_snapshot

    manifest_path = build_sample_snapshot(config, overwrite=overwrite)
    typer.echo(f"Sample snapshot completed: {manifest_path}")


@app.command("split")
def split_command(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Temporal split configuration path.",
        ),
    ] = Path("configs/data_small.yaml"),
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Replace existing temporal split files.",
        ),
    ] = False,
) -> None:
    """Create time-based train, label, validation, and test splits."""
    from hm_recsys.data.split import build_temporal_splits

    manifest_path = build_temporal_splits(
        config,
        overwrite=overwrite,
    )

    typer.echo(f"Temporal split completed: {manifest_path}")


@app.command("evaluate")
def evaluate_command(
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Evaluation configuration path.")
    ] = Path("configs/data_small.yaml"),
) -> None:
    """Evaluate both popularity baselines on the validation split."""
    from hm_recsys.pipelines.evaluate import evaluate_popularity

    output = evaluate_popularity(config)
    typer.echo(f"Evaluation completed: {output}")


@app.command("train-item-to-item")
def train_items(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Fit and save sparse item neighbors from the train split."""
    from hm_recsys.pipelines.item_to_item import train_item_to_item

    typer.echo(train_item_to_item(config))


@app.command("evaluate-item-to-item")
def evaluate_items(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True, file_okay=False)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Compare saved item neighbors and popularity baselines on validation."""
    from hm_recsys.pipelines.evaluate import evaluate_models

    typer.echo(evaluate_models(config, model_dir))


@app.command("train-als")
def train_als_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Train CPU ALS on binary train interactions."""
    from hm_recsys.pipelines.als import train_als

    typer.echo(train_als(config))


@app.command("evaluate-als")
def evaluate_als_command(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True, file_okay=False)],
    item_model_dir: Annotated[Path, typer.Option("--item-model-dir", exists=True, file_okay=False)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Compare six candidate rankings on the validation split."""
    from hm_recsys.pipelines.evaluate import evaluate_models

    typer.echo(evaluate_models(config, item_model_dir, als_dir=model_dir))


@app.command("generate-als-candidates")
def generate_als_command(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True, file_okay=False)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
    customers: Annotated[
        Path | None,
        typer.Option(help="Recipient Parquet with customer_id. Defaults to validation users."),
    ] = None,
) -> None:
    """Write ranked ALS and fallback candidates in Parquet batches."""
    from hm_recsys.pipelines.als import generate_candidates

    typer.echo(generate_candidates(config, model_dir, customers))


@app.command("build-ranking-dataset")
def ranking_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
    model_dir: Annotated[
        Path | None, typer.Option("--model-dir", exists=True, file_okay=False)
    ] = None,
) -> None:
    """Build a temporal ranking dataset from train-user ALS candidates."""
    from hm_recsys.pipelines.ranking import build_ranking_dataset

    typer.echo(build_ranking_dataset(config, model_dir))


@app.command("train-ranker")
def train_ranker_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
    dataset_dir: Annotated[Path | None, typer.Option("--dataset-dir")] = None,
) -> None:
    """Fit and compare baseline and compact LambdaRank models."""
    from hm_recsys.pipelines.ranker import train_rankers

    typer.echo(train_rankers(config, dataset_dir))


@app.command("evaluate-ranker")
def evaluate_ranker_command(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Evaluate a saved ranker on its frozen validation candidates."""
    from hm_recsys.pipelines.ranker import evaluate_saved

    typer.echo(evaluate_saved(config, model_dir))


@app.command("rerank")
def rerank_command(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Score saved validation candidates and write constrained recommendations."""
    from hm_recsys.pipelines.ranker import evaluate_saved

    typer.echo(evaluate_saved(config, model_dir) / "reranked_recommendations.parquet")


@app.command("run-hybrid-experiments")
def hybrid_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path(
        "configs/data_small_temporal.yaml"
    ),
) -> None:
    """Run the fixed-budget temporal retrieval and ranking comparison."""
    from hm_recsys.pipelines.hybrid import run_hybrid_experiments

    typer.echo(run_hybrid_experiments(config))


@app.command("build-model-bundle")
def build_bundle_command(
    config: Path = Path("configs/data_medium_temporal.yaml"),
    run_dir: Path | None = None,
    version: str | None = None,
) -> None:
    """Export historical retrieval state and publish after full offline parity."""
    from hm_recsys.pipelines.build_bundle import build_model_bundle

    typer.echo(build_model_bundle(config, run_dir, version))


@app.command("validate-model-bundle")
def validate_bundle_command(
    bundle_dir: Annotated[Path, typer.Option()],
    run_dir: Path | None = None,
    config: Path = Path("configs/data_medium_temporal.yaml"),
) -> None:
    """Verify a standalone bundle, optionally replay its full reference run."""
    import json

    from hm_recsys.serving import ModelBundle

    bundle = ModelBundle.load(bundle_dir)
    if run_dir is None:
        typer.echo(f"Verified {bundle.manifest['model_version']}")
    else:
        from hm_recsys.config import PROJECT_ROOT
        from hm_recsys.monitoring.ranking import ResourceMonitor
        from hm_recsys.pipelines.bundle_parity import compare_reference

        silver = (
            PROJECT_ROOT
            / load_config(config)["paths"]["silver_dir"]
            / bundle.manifest["dataset_name"]
        )
        with ResourceMonitor():
            typer.echo(
                json.dumps(compare_reference(bundle, run_dir, silver / "evaluation_users.parquet"))
            )


@app.command("benchmark-model-bundle")
def benchmark_bundle_command(
    bundle_dir: Annotated[Path, typer.Option()],
    requests: int = 1000,
    report_dir: Path = Path("reports/resource_usage"),
) -> None:
    """Benchmark a relocated bundle in a fresh Python process."""
    import json
    from uuid import uuid4

    from hm_recsys.serving.benchmark import benchmark

    stats = benchmark(bundle_dir, requests)
    report_dir.mkdir(parents=True, exist_ok=True)
    output = report_dir / f"bundle_benchmark_{bundle_dir.name}_{uuid4().hex}.json"
    output.write_text(json.dumps(stats, indent=2) + "\n")
    typer.echo(output)


@app.command("recommend")
def recommend_command(
    bundle_dir: Annotated[Path, typer.Option()],
    customer_id: Annotated[str, typer.Option()],
    k: int = 10,
) -> None:
    """Generate top-k recommendations from a standalone model bundle."""
    import json

    from hm_recsys.serving import ModelBundle, Recommender

    typer.echo(json.dumps(Recommender(ModelBundle.load(bundle_dir)).recommend(customer_id, k)))


@app.command("train-tracked")
def train_tracked_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path(
        "configs/data_medium_temporal.yaml"
    ),
    experiment: Annotated[str | None, typer.Option("--experiment")] = None,
    version: Annotated[str | None, typer.Option("--version")] = None,
    tracking_uri: Annotated[str | None, typer.Option("--tracking-uri")] = None,
    artifact_root: Annotated[str | None, typer.Option("--artifact-root")] = None,
    experiment_name: Annotated[str | None, typer.Option("--experiment-name")] = None,
) -> None:
    """Train the selected hybrid model, build a candidate bundle, and track in MLflow."""
    import json

    from hm_recsys.tracking import run_tracked_training

    typer.echo(
        json.dumps(
            run_tracked_training(
                config,
                experiment=experiment,
                version=version,
                tracking_uri=tracking_uri,
                artifact_root=artifact_root,
                experiment_name=experiment_name,
            ),
            indent=2,
        )
    )


@app.command("log-existing-run")
def log_existing_run_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path(
        "configs/data_medium_temporal.yaml"
    ),
    run_dir: Annotated[Path | None, typer.Option("--run-dir")] = None,
    bundle_dir: Annotated[Path | None, typer.Option("--bundle-dir")] = None,
    tracking_uri: Annotated[str | None, typer.Option("--tracking-uri")] = None,
    artifact_root: Annotated[str | None, typer.Option("--artifact-root")] = None,
    experiment_name: Annotated[str | None, typer.Option("--experiment-name")] = None,
) -> None:
    """Import an existing validated hybrid run and bundle into MLflow."""
    import json

    from hm_recsys.tracking import track_existing_run

    typer.echo(
        json.dumps(
            track_existing_run(
                config,
                run_dir=run_dir,
                bundle_dir=bundle_dir,
                tracking_uri=tracking_uri,
                artifact_root=artifact_root,
                experiment_name=experiment_name,
            ),
            indent=2,
        )
    )


@app.command("run-training-flow")
def run_training_flow_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path(
        "configs/data_medium_temporal.yaml"
    ),
    experiment: Annotated[str | None, typer.Option("--experiment")] = None,
    version: Annotated[str | None, typer.Option("--version")] = None,
    data_mode: Annotated[str, typer.Option("--data-mode")] = "existing",
    tracking_uri: Annotated[str | None, typer.Option("--tracking-uri")] = None,
    artifact_root: Annotated[str | None, typer.Option("--artifact-root")] = None,
    experiment_name: Annotated[str | None, typer.Option("--experiment-name")] = None,
) -> None:
    """Orchestrate training, evaluation, bundling, and MLflow logging with Prefect."""
    import json
    import os

    from hm_recsys.config import PROJECT_ROOT

    prefect_home = PROJECT_ROOT / ".prefect"
    os.environ.setdefault("PREFECT_HOME", str(prefect_home))
    os.environ.setdefault("PREFECT_MEMO_STORE_PATH", str(prefect_home / "memo_store.toml"))
    os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

    from hm_recsys.orchestration.training import run_training_flow

    typer.echo(
        json.dumps(
            run_training_flow(
                config_path=config,
                experiment=experiment,
                version=version,
                data_mode=data_mode,
                tracking_uri=tracking_uri,
                artifact_root=artifact_root,
                experiment_name=experiment_name,
            ),
            indent=2,
        )
    )


@app.command("evaluate-final-test")
def evaluate_final_test_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path(
        "configs/data_medium_temporal.yaml"
    ),
    protocol: Annotated[str, typer.Option("--protocol")] = "frozen_serving_bundle",
    output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
    log_mlflow: Annotated[bool, typer.Option("--log-mlflow/--no-log-mlflow")] = True,
    tracking_uri: Annotated[str | None, typer.Option("--tracking-uri")] = None,
    artifact_root: Annotated[str | None, typer.Option("--artifact-root")] = None,
    experiment_name: Annotated[str, typer.Option("--experiment-name")] = (
        "hm-recsys-final-evaluation"
    ),
) -> None:
    """Evaluate frozen models on held-out test.parquet and log aggregate results."""
    import json

    from hm_recsys.pipelines.final_evaluation import run_final_evaluation

    typer.echo(
        json.dumps(
            run_final_evaluation(
                config_path=config,
                protocol=protocol,
                output_dir=output_dir,
                log_mlflow=log_mlflow,
                tracking_uri=tracking_uri,
                artifact_root=artifact_root,
                experiment_name=experiment_name,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
