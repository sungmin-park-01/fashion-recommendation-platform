from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.models.item_to_item import ItemSettings, ItemToItem


def train_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def snapshot_id(directory: Path) -> str | None:
    path = directory / "snapshot_id"
    return path.read_text() if path.exists() else None


def bind_model_snapshot(train: Path, model: Path) -> None:
    identity = snapshot_id(train.parent)
    if identity is not None:
        (model / "snapshot_id").write_text(identity)


def check_model_snapshot(train: Path, model: Path) -> None:
    if snapshot_id(train.parent) != snapshot_id(model):
        raise ValueError("Model and dataset snapshot IDs disagree.")


def train_item_to_item(config_path: str | Path) -> Path:
    config = load_config(config_path)
    sample = str(config["sample"]["name"])
    paths = config["paths"]
    train = PROJECT_ROOT / str(paths["gold_dir"]) / sample / "splits/train.parquet"
    root = PROJECT_ROOT / str(paths["artifact_dir"]) / sample / "item_to_item"
    settings = ItemSettings(**config["item_to_item"])
    digest = train_digest(train)
    model = ItemToItem.fit(pl.scan_parquet(train), settings)
    root.mkdir(parents=True, exist_ok=True)
    output = root / uuid4().hex
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "model"
        model.save(stage)
        bind_model_snapshot(train, stage)
        (stage / "train.sha256").write_text(digest, encoding="ascii")
        stage.rename(output)
    return output
