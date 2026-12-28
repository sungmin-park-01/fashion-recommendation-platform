"""Portable, read-only serving state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.sparse import load_npz  # type: ignore[import-untyped]

from hm_recsys.features.ranking import FEATURES
from hm_recsys.models.als import ALSModel, ALSSettings
from hm_recsys.models.hybrid import EXPERIMENTS, HYBRID_FEATURES, SOURCES
from hm_recsys.models.item_to_item import ItemSettings, ItemToItem
from hm_recsys.models.ranker import load_booster
from hm_recsys.utils.artifacts import train_digest

EXTENDED = {**FEATURES, **HYBRID_FEATURES}
COMPONENTS = (
    "als/als.npz",
    "als/interactions.npz",
    "item_to_item/neighbors.npz",
    "features/users.parquet",
    "features/catalog.parquet",
    "popularity/global.parquet",
    "popularity/recent.parquet",
    "ranker/model.txt",
    "ranker/feature_schema.json",
    "provenance.json",
)


@dataclass
class ModelBundle:
    manifest: dict[str, Any]
    als: ALSModel
    neighbors: ItemToItem
    ranker: lgb.Booster
    users: pl.DataFrame
    catalog: pl.DataFrame
    recent: list[int]
    user_rows: dict[str, int]
    item_indices: dict[int, int]

    @classmethod
    def load(cls, bundle_path: str | Path) -> ModelBundle:
        root = Path(bundle_path)
        if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
            raise ValueError("Bundle contains a symbolic link.")
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if actual != {*COMPONENTS, "manifest.json"}:
            raise ValueError(
                f"Unexpected or missing bundle files: {actual ^ {*COMPONENTS, 'manifest.json'}}"
            )
        m = json.loads((root / "manifest.json").read_text())
        if m["bundle_schema_version"] != 1:
            raise ValueError("Unsupported bundle schema version.")
        inventory = m["files"]
        if set(inventory) != set(COMPONENTS):
            raise ValueError("Invalid component inventory.")
        for name, entry in inventory.items():
            path = root / name
            if path.stat().st_size != entry["size_bytes"] or train_digest(path) != entry["sha256"]:
                raise ValueError(f"Bundle checksum or size mismatch: {name}")
        if sum(v["size_bytes"] for v in inventory.values()) != m["component_bytes"]:
            raise ValueError("Bundle component size mismatch.")
        provenance = json.loads((root / "provenance.json").read_text())
        if any(m[k] != v for k, v in provenance.items()) or (
            provenance["ranker_sha256"] != inventory["ranker/model.txt"]["sha256"]
        ):
            raise ValueError("Model, snapshot or settings mismatch.")
        schema = json.loads((root / "ranker/feature_schema.json").read_text())
        if (
            schema != dict(features=list(EXTENDED), dtypes=[str(v) for v in EXTENDED.values()])
            or m["feature_names"] != schema["features"]
            or m["feature_dtypes"] != schema["dtypes"]
            or m["feature_count"] != 20
        ):
            raise ValueError("Extended feature order, count or dtype mismatch.")
        if (
            m["model_version"] != f"{m['dataset_name']}/{m['bundle_version']}"
            or m["source_experiment"] not in ("B", "E")
            or list(EXPERIMENTS[m["source_experiment"]]) != m["selected_sources"]
        ):
            raise ValueError("Unsupported extended source configuration.")
        h = m["hybrid"]
        if not (
            h["source_k"] == h["candidate_k"] == m["als_settings"]["candidate_k"] == 100
            and h["rrf_k"] > 0
            and set(h["weights"]) == set(SOURCES)
            and all(np.isfinite(w) and w > 0 for w in h["weights"].values())
        ):
            raise ValueError("Invalid retrieval settings.")
        users = pl.read_parquet(root / "features/users.parquet")
        catalog = pl.read_parquet(root / "features/catalog.parquet")
        expected_users = {name for name in FEATURES if name.startswith("user_")} | {
            "user_idx",
            "customer_id",
            "in_als",
            "favorite",
            "days_since_last_purchase",
        }
        expected_catalog = {name for name in FEATURES if name.startswith("item_")} | {
            "item_idx",
            "article_id",
            "product_code",
            "product_type_no",
        }
        if set(users.columns) != expected_users or set(catalog.columns) != expected_catalog:
            raise ValueError("Unexpected feature table columns.")
        items = catalog.select("item_idx", "article_id")
        ids = users.select("user_idx", "customer_id")
        for mapping, idx in [
            (ids, "user_idx"),
            (items, "item_idx"),
        ]:
            if (
                mapping.schema[idx] != pl.Int32
                or not mapping[idx].is_sorted()
                or any(c.null_count() or c.n_unique() != mapping.height for c in mapping)
            ):
                raise ValueError("Invalid user or item mapping.")
        if (
            items.height != m["item_count"]
            or ids.height != m["user_count"]
            or not np.array_equal(items["item_idx"], np.arange(items.height))
            or not items["article_id"].is_sorted()
        ):
            raise ValueError("Catalog mapping/count mismatch.")
        popular = pl.read_parquet(root / "popularity/global.parquet")["article_id"].to_list()
        recent = pl.read_parquet(root / "popularity/recent.parquet")["article_id"].to_list()
        if (
            len(popular) != items.height
            or set(popular) != set(items["article_id"])
            or len(set(recent)) != len(recent)
            or not set(recent) <= set(popular)
        ):
            raise ValueError("Popularity list and catalog mismatch.")
        active = users.filter(pl.col("in_als")).select(ids.columns)
        als = ALSModel.load_serving(
            root / "als", active, items, popular, ALSSettings(**m["als_settings"])
        )
        sim = load_npz(root / "item_to_item/neighbors.npz")
        for matrix in [als.matrix, sim]:
            if matrix.format != "csr" or matrix.dtype != np.float32:
                raise ValueError("Expected Float32 CSR matrix.")
            matrix.check_format(full_check=True)
        n = items.height
        if (
            active.is_empty()
            or als.matrix.shape != (active.item(-1, "user_idx") + 1, n)
            or not np.array_equal(np.flatnonzero(np.diff(als.matrix.indptr)), active["user_idx"])
            or als.solver.item_factors.shape != (n, als.settings.factors)
            or als.solver.user_factors.shape != (als.matrix.shape[0], als.settings.factors)
            or sim.shape != (n, n)
            or np.diff(sim.indptr).max() > m["item_settings"]["top_k_neighbors"]
        ):
            raise ValueError("Model matrix shape or index mapping mismatch.")
        neighbors = ItemToItem(sim, items, popular, ItemSettings(**m["item_settings"]))
        return cls(
            m,
            als,
            neighbors,
            load_booster(root / "ranker/model.txt", EXTENDED),
            users,
            catalog,
            recent,
            {u: i for i, u in enumerate(users["customer_id"])},
            dict(items.select("article_id", "item_idx").iter_rows()),
        )
