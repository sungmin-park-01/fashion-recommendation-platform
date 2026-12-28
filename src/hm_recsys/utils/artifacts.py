from hashlib import file_digest
from pathlib import Path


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
