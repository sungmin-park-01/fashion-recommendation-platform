"""Benchmark a fresh local Uvicorn worker. Only aggregate timings are persisted."""

import argparse
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import psutil


def timings(samples):
    if not samples:
        return None
    return dict(
        mean=float(np.mean(samples)),
        **{f"p{q}": float(np.percentile(samples, q)) for q in (50, 95, 99)},
    )


def benchmark(bundle, output):
    rng = random.Random(42)
    users = (
        pl.read_parquet(bundle / "features/users.parquet", columns=["customer_id", "in_als"])
        .filter(pl.col("in_als"))["customer_id"]
        .to_list()
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    # Pass a bound socket to the child to avoid a port-selection race.
    with socket.socket() as sock, tempfile.TemporaryFile(mode="w+") as log:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        start = time.perf_counter()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "hm_recsys.api.main:app",
                "--workers",
                "1",
                "--fd",
                str(sock.fileno()),
            ],
            pass_fds=(sock.fileno(),),
            stdout=log,
            stderr=log,
            env={
                **os.environ,
                "MODEL_BUNDLE_DIR": str(bundle.resolve()),
                "POLARS_MAX_THREADS": "4",
                "OMP_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        server = psutil.Process(proc.pid)
        peak = 0
        stop = threading.Event()

        def watch():
            nonlocal peak
            while not stop.wait(0.025):
                try:
                    rss = server.memory_info().rss
                except psutil.NoSuchProcess:
                    return
                peak = max(peak, rss)
                if rss > 10_000_000_000:
                    proc.terminate()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            with httpx.Client(
                base_url=url,
                timeout=10,
                trust_env=False,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=20),
            ) as client:
                while True:
                    if proc.poll() is not None or time.perf_counter() - start > 30:
                        raise RuntimeError("Uvicorn failed to become ready")
                    try:
                        if client.get("/ready").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.02)
                startup = time.perf_counter() - start
                checkpoints = {}

                def checkpoint(name):
                    checkpoints[name] = dict(
                        rss_bytes=server.memory_info().rss, swap_bytes=psutil.swap_memory().used
                    )

                checkpoint("ready")

                def request(pair):
                    customer, kind = pair
                    t = time.perf_counter()
                    try:
                        r = client.get("/recommendations/" + customer)
                        ok = r.status_code == 200
                        timeout = False
                    except httpx.TimeoutException:
                        ok, timeout = False, True
                    except httpx.TransportError:
                        ok, timeout = False, False
                    return kind, (time.perf_counter() - t) * 1000, ok, timeout

                first = request((users[0], "known"))
                if not first[2]:
                    raise RuntimeError("First recommendation failed")

                def audience(n, label):
                    known = iter(rng.sample(users, n - n // 10))
                    return [
                        (f"stage12-new-{label}-{i}", "new")
                        if i % 10 == 0
                        else (next(known), "known")
                        for i in range(n)
                    ]

                if not all(request(x)[2] for x in audience(20, "warmup")):
                    raise RuntimeError("Warmup failed")
                checkpoint("warmup")
                scenarios = []
                for n, concurrency in [
                    (100, 1),
                    (1000, 1),
                    (200, 5),
                    (200, 10),
                    (200, 20),
                    (200, 20),
                ]:
                    key = f"run{len(scenarios)}"
                    recipients = audience(n, key)
                    records = []
                    began = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=concurrency) as executor:
                        for i, record in enumerate(executor.map(request, recipients), 1):
                            records.append(record)
                            if n == 1000 and i == 500:
                                checkpoint("sequential_1000_midpoint")
                    elapsed = time.perf_counter() - began
                    checkpoint(key)
                    good = [ms for _, ms, ok, _ in records if ok]
                    scenarios.append(
                        dict(
                            n=n,
                            concurrency=concurrency,
                            success=len(good),
                            timeouts=sum(r[3] for r in records),
                            error_rate=1 - len(good) / n,
                            requests_per_second=len(good) / elapsed,
                            rtt_ms=timings(good),
                            by_kind_ms={
                                k: timings([ms for kind, ms, ok, _ in records if kind == k and ok])
                                for k in ("known", "new")
                            },
                        )
                    )
                # Verify complete payloads over the socket, outside the timed runs.
                batch = [user for user, _ in audience(10, "parity")] * 2

                def payload(user):
                    response = client.get("/recommendations/" + user)
                    response.raise_for_status()
                    data = response.json()
                    data.pop("latency_ms")
                    return data

                expected = {user: payload(user) for user in sorted(set(batch))}
                with ThreadPoolExecutor(max_workers=10) as pool:
                    if list(pool.map(payload, batch)) != [expected[user] for user in batch]:
                        raise RuntimeError("Concurrent recommendation mismatch")
                examples = {}
                for endpoint in [
                    "/health",
                    "/recommendations/stage12-example?k=1",
                    "/similar-items/0108775015?k=1",
                ]:
                    examples[endpoint] = json.loads(
                        subprocess.check_output(["curl", "--noproxy", "*", "-sS", url + endpoint])
                    )
            stop.set()
            watcher.join()
        finally:
            stop.set()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
            watcher.join()
        if peak > 10_000_000_000:
            raise RuntimeError("Worker RSS exceeded 10 GB")
        log.seek(0)
        content = log.read()
        if any(v in content for v in users) or "stage12-example" in content:
            raise RuntimeError("Access log contains a customer ID")
        load = re.search(r"model_ready .*?load_ms=([\d.]+)", content)
        result = dict(
            dataset=manifest["dataset_name"],
            model_version=manifest["model_version"],
            seed=42,
            warmup=20,
            timeout_seconds=10,
            keepalive=True,
            startup_seconds=startup,
            model_load_ms=float(load[1]),
            first_ms=first[1],
            peak_rss_bytes=peak,
            memory=checkpoints,
            scenarios=scenarios,
            concurrent_parity_requests=len(batch),
            access_log_redaction_verified=True,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(output, json.dumps(examples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.bundle_dir, args.output)
