from pathlib import Path
from typing import Annotated

import typer

from hm_recsys.config import load_config
from hm_recsys.data.ingest import ingest_raw_csvs
from hm_recsys.data.sample import build_sample_snapshot
from hm_recsys.data.split import build_temporal_splits
from hm_recsys.pipelines.als import generate_candidates, train_als
from hm_recsys.pipelines.evaluate import evaluate_models, evaluate_popularity
from hm_recsys.pipelines.item_to_item import train_item_to_item
from hm_recsys.pipelines.ranking import build_ranking_dataset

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
    output = evaluate_popularity(config)
    typer.echo(f"Evaluation completed: {output}")


@app.command("train-item-to-item")
def train_items(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Fit and save sparse item neighbors from the train split."""
    typer.echo(train_item_to_item(config))


@app.command("evaluate-item-to-item")
def evaluate_items(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True, file_okay=False)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Compare saved item neighbors and popularity baselines on validation."""
    typer.echo(evaluate_models(config, model_dir))


@app.command("train-als")
def train_als_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Train CPU ALS on binary train interactions."""
    typer.echo(train_als(config))


@app.command("evaluate-als")
def evaluate_als_command(
    model_dir: Annotated[Path, typer.Option("--model-dir", exists=True, file_okay=False)],
    item_model_dir: Annotated[Path, typer.Option("--item-model-dir", exists=True, file_okay=False)],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
) -> None:
    """Compare six candidate rankings on the validation split."""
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
    typer.echo(generate_candidates(config, model_dir, customers))


@app.command("build-ranking-dataset")
def ranking_command(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/data_small.yaml"),
    model_dir: Annotated[
        Path | None, typer.Option("--model-dir", exists=True, file_okay=False)
    ] = None,
) -> None:
    """Build a temporal ranking dataset from train-user ALS candidates."""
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


if __name__ == "__main__":
    app()
