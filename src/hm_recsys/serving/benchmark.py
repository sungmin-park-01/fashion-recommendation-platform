"""Measure a cold load and sequential, single-request inference in a fresh process."""

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]

from hm_recsys.monitoring.ranking import ResourceMonitor
from hm_recsys.serving import ModelBundle, Recommender


def measure(path: Path, requests: int) -> dict[str, Any]:
    if requests < 1000:
        raise ValueError("Warm benchmarks require at least 1,000 requests.")
    process = psutil.Process()
    before = process.memory_info().rss
    with ResourceMonitor(8) as load:
        start = perf_counter()
        bundle = ModelBundle.load(path)
        elapsed = perf_counter() - start
        after = process.memory_info().rss
    load_peak = load.stats()["peak_rss_bytes"]
    api = Recommender(bundle)
    rng = random.Random(42)
    ids = bundle.users["customer_id"]
    start = perf_counter()
    api.recommend(ids[0])
    first = perf_counter() - start
    for _ in range(20):
        api.recommend(ids[rng.randrange(len(ids))])
    samples = []
    warm_start = perf_counter()
    for i in range(requests):
        customer = ids[rng.randrange(len(ids))] if i % 10 else "stage11-unknown"
        start = perf_counter()
        api.recommend(customer)
        samples.append(perf_counter() - start)
    warm_elapsed = perf_counter() - warm_start
    times = np.asarray(samples) * 1000
    return dict(
        requests=requests,
        seed=42,
        load_seconds=elapsed,
        rss_before=before,
        rss_after=after,
        rss_increment=after - before,
        load_peak_rss_bytes=load_peak,
        first_ms=first * 1000,
        mean_ms=float(times.mean()),
        p50_ms=float(np.percentile(times, 50)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)),
        sequential_requests_per_second=requests / warm_elapsed,
        total_bytes=sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
    )


def benchmark(path: Path, requests: int) -> dict[str, Any]:
    with TemporaryDirectory() as temp:
        copy = Path(temp) / "bundle"
        # Preserve links for the loader to reject them.
        shutil.copytree(path, copy, symlinks=True)
        result = subprocess.run(
            [sys.executable, "-I", "-m", "hm_recsys.serving.benchmark", str(copy), str(requests)],
            cwd=temp,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        values: dict[str, Any] = json.loads(result.stdout)
        return values


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), int(sys.argv[2]))))
