import subprocess
import sys

import pytest


def test_api_does_not_import_mlops_packages() -> None:
    pytest.importorskip("fastapi")
    script = (
        "import sys, hm_recsys.api.main; "
        "assert 'mlflow' not in sys.modules, 'mlflow imported by API'; "
        "assert 'prefect' not in sys.modules, 'prefect imported by API'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
