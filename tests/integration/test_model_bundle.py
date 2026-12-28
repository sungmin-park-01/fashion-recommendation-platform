import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hm_recsys.config import PROJECT_ROOT, load_config
from hm_recsys.pipelines.bundle_parity import compare_reference
from hm_recsys.serving import ModelBundle, Recommender


@pytest.mark.integration
@pytest.mark.parametrize("dataset", ["small_temporal", "medium_temporal"])
def test_full_parity_and_standalone_process(dataset: str, tmp_path: Path) -> None:
    cfg = load_config(f"configs/data_{dataset}.yaml")
    run_id = cfg["serving"]["source_run_id"]
    root = PROJECT_ROOT / "artifacts"
    path = root / "model_bundle" / dataset / f"v1-{run_id}"
    if not path.exists():
        pytest.skip("Build the pinned Stage 11 bundle first.")
    bundle = ModelBundle.load(path)
    result = compare_reference(
        bundle,
        root / dataset / "hybrid" / run_id,
        PROJECT_ROOT / "data/silver" / dataset / "evaluation_users.parquet",
    )
    assert result["compared_users"] == {"small_temporal": 525, "medium_temporal": 2119}[dataset]
    assert result["exact_top10_rate"] == result["exact_top100_rate"] == 1
    api = Recommender(bundle)
    expected = [api.recommend(bundle.users["customer_id"][0]), api.recommend("stage11-new")]
    shutil.copytree(path, tmp_path / "bundle")
    script = """
import json, sys
from pathlib import Path
from unittest.mock import patch
from hm_recsys.serving import ModelBundle, Recommender
from hm_recsys.models.als import ALSModel
from hm_recsys.models.item_to_item import ItemToItem
from hm_recsys.models.popularity import Popularity
import polars as pl

assert not any(k.startswith('hm_recsys.pipelines') for k in sys.modules)
read = pl.read_parquet
root = Path('bundle').resolve()
def contained(path, *args, **kwargs):
    assert Path(path).resolve().is_relative_to(root)
    return read(path, *args, **kwargs)
with (
    patch.object(ALSModel, 'fit', side_effect=AssertionError),
    patch.object(ItemToItem, 'fit', side_effect=AssertionError),
    patch.object(Popularity, 'fit', side_effect=AssertionError),
    patch.object(pl, 'scan_parquet', side_effect=AssertionError),
    patch.object(pl, 'read_parquet', contained),
):
    bundle=ModelBundle.load(root)
    instance=Recommender(bundle)
    with (
        patch.object(ModelBundle, 'load', side_effect=AssertionError),
        patch.object(pl, 'read_parquet', side_effect=AssertionError),
    ):
        customer = bundle.users['customer_id'][0]
        print(json.dumps([instance.recommend(customer), instance.recommend('stage11-new')]))
"""
    result_process = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result_process.stdout) == expected
