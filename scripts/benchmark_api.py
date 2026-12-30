"""Benchmark a local Uvicorn worker or a running Docker API container."""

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


def _parse_size_to_bytes(raw: str) -> int:
    match = re.match(r"^\s*([\d.]+)\s*([KMGT]?i?B)\s*$", raw)
    if not match:
        raise ValueError(f"Unrecognized memory string: {raw!r}")
    value = float(match.group(1))
    unit = match.group(2)
    scale = {
        "B": 1,
        "KB": 1_000,
        "MB": 1_000_000,
        "GB": 1_000_000_000,
        "TB": 1_000_000_000_000,
        "KiB": 1024,
        "MiB": 1024**2,
        "GiB": 1024**3,
        "TiB": 1024**4,
    }[unit]
    return int(round(value * scale))


def _proc_status_bytes(container: str) -> dict[str, int]:
    out = subprocess.check_output(
        ["docker", "exec", container, "cat", "/proc/1/status"], text=True
    )
    values = {}
    for key in ("VmRSS", "VmHWM"):
        match = re.search(rf"^{key}:\s+(\d+)\s+kB$", out, re.MULTILINE)
        if match:
            values[key.lower() + "_bytes"] = int(match.group(1)) * 1024
    return values


def _docker_mem_stats(containers: list[str]) -> dict[str, dict[str, int | str]]:
    if not containers:
        return {}
    out = subprocess.check_output(
        [
            "docker",
            "stats",
            "--no-stream",
            "--format",
            "{{.Name}}\t{{.MemUsage}}\t{{.MemPerc}}",
            *containers,
        ],
        text=True,
    )
    parsed = {}
    for line in out.strip().splitlines():
        name, usage, perc = line.split("\t")
        used_str, limit_str = [part.strip() for part in usage.split("/")]
        parsed[name] = dict(
            mem_used_bytes=_parse_size_to_bytes(used_str),
            mem_limit_bytes=_parse_size_to_bytes(limit_str),
            mem_usage=usage,
            mem_perc=perc,
        )
    return parsed


def _run_workload(client, users, checkpoint, max_concurrency):
    rng = random.Random(42)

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
            (f"stage12-new-{label}-{i}", "new") if i % 10 == 0 else (next(known), "known")
            for i in range(n)
        ]

    if not all(request(x)[2] for x in audience(20, "warmup")):
        raise RuntimeError("Warmup failed")
    checkpoint("warmup")
    plan = [
        (100, 1),
        (1000, 1),
        (200, 5),
        (200, 10),
        (200, 20),
        (200, 20),
    ]
    scenarios = []
    for n, concurrency in [step for step in plan if step[1] <= max_concurrency]:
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
        r = client.get(endpoint)
        r.raise_for_status()
        examples[endpoint] = r.json()
    return first[1], scenarios, len(batch), examples


def benchmark(bundle, output, max_concurrency=20):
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
                first_ms, scenarios, parity_n, examples = _run_workload(
                    client, users, checkpoint, max_concurrency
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
            mode="local",
            dataset=manifest["dataset_name"],
            model_version=manifest["model_version"],
            seed=42,
            warmup=20,
            timeout_seconds=10,
            keepalive=True,
            startup_seconds=startup,
            model_load_ms=float(load[1]),
            first_ms=first_ms,
            peak_rss_bytes=peak,
            memory=checkpoints,
            scenarios=scenarios,
            concurrent_parity_requests=parity_n,
            access_log_redaction_verified=True,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(output, json.dumps(examples))


def benchmark_docker(
    bundle: Path,
    output: Path,
    base_url: str,
    container: str,
    postgres_container: str | None = None,
    prometheus_container: str | None = None,
    startup_seconds: float | None = None,
    max_concurrency: int = 20,
):
    users = (
        pl.read_parquet(bundle / "features/users.parquet", columns=["customer_id", "in_als"])
        .filter(pl.col("in_als"))["customer_id"]
        .to_list()
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    docker_info = json.loads(
        subprocess.check_output(["docker", "info", "--format", "{{json .}}"], text=True)
    )
    inspect = json.loads(subprocess.check_output(["docker", "inspect", container], text=True))[0]
    image_ref = inspect["Config"]["Image"]
    image_inspect = json.loads(
        subprocess.check_output(["docker", "image", "inspect", image_ref], text=True)
    )[0]
    containers = [
        container,
        *([postgres_container] if postgres_container else []),
        *([prometheus_container] if prometheus_container else []),
    ]
    checkpoints = {}
    peak_rss = 0
    peak_container_bytes = 0
    peak_prom_container_bytes = 0
    peak_combined_bytes = 0
    swap_before = psutil.swap_memory().used
    max_swap_growth = 0

    def checkpoint(name):
        nonlocal peak_rss, peak_container_bytes, peak_prom_container_bytes
        nonlocal peak_combined_bytes, max_swap_growth
        proc_mem = _proc_status_bytes(container)
        stats = _docker_mem_stats(containers)
        swap = psutil.swap_memory().used
        max_swap_growth = max(max_swap_growth, swap - swap_before)
        peak_rss = max(peak_rss, proc_mem.get("vmrss_bytes", 0), proc_mem.get("vmhwm_bytes", 0))
        if container in stats:
            peak_container_bytes = max(
                peak_container_bytes, int(stats[container]["mem_used_bytes"])
            )
        if prometheus_container and prometheus_container in stats:
            peak_prom_container_bytes = max(
                peak_prom_container_bytes, int(stats[prometheus_container]["mem_used_bytes"])
            )
        combined = sum(int(v["mem_used_bytes"]) for v in stats.values())
        peak_combined_bytes = max(peak_combined_bytes, combined)
        checkpoints[name] = dict(
            **proc_mem,
            containers=stats,
            swap_bytes=swap,
        )

    stop = threading.Event()

    def watch():
        nonlocal peak_rss
        while not stop.wait(0.25):
            try:
                proc_mem = _proc_status_bytes(container)
                peak_rss = max(
                    peak_rss, proc_mem.get("vmrss_bytes", 0), proc_mem.get("vmhwm_bytes", 0)
                )
            except subprocess.CalledProcessError:
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        with httpx.Client(
            base_url=base_url,
            timeout=10,
            trust_env=False,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=20),
        ) as client:
            ready = client.get("/ready")
            ready.raise_for_status()
            checkpoint("ready")
            first_ms, scenarios, parity_n, examples = _run_workload(
                client, users, checkpoint, max_concurrency
            )
    finally:
        stop.set()
        watcher.join()

    logs = subprocess.check_output(
        ["docker", "logs", container], text=True, stderr=subprocess.STDOUT
    )
    if any(v in logs for v in users) or "stage12-example" in logs:
        raise RuntimeError("Container logs contain a customer ID")
    load_matches = re.findall(r"model_ready .*?load_ms=([\d.]+)", logs)
    load_ms = float(load_matches[-1]) if load_matches else None

    post_inspect = json.loads(subprocess.check_output(["docker", "inspect", container], text=True))[
        0
    ]
    container_info = dict(
        name=container,
        image=image_ref,
        image_size_bytes=image_inspect["Size"],
        image_platform=(
            f"{image_inspect.get('Os', 'linux')}/{image_inspect.get('Architecture', '')}"
        ),
        memory_limit_bytes=inspect["HostConfig"]["Memory"],
        oom_killed=post_inspect["State"]["OOMKilled"],
        restart_count=post_inspect["RestartCount"],
    )
    pg_info = None
    if postgres_container:
        pg_inspect = json.loads(
            subprocess.check_output(["docker", "inspect", postgres_container], text=True)
        )[0]
        pg_info = dict(
            name=postgres_container,
            image=pg_inspect["Config"]["Image"],
            memory_limit_bytes=pg_inspect["HostConfig"]["Memory"],
            oom_killed=pg_inspect["State"]["OOMKilled"],
            restart_count=pg_inspect["RestartCount"],
        )

    prom_info = None
    if prometheus_container:
        pr_inspect = json.loads(
            subprocess.check_output(["docker", "inspect", prometheus_container], text=True)
        )[0]
        prom_info = dict(
            name=prometheus_container,
            image=pr_inspect["Config"]["Image"],
            memory_limit_bytes=pr_inspect["HostConfig"]["Memory"],
            oom_killed=pr_inspect["State"]["OOMKilled"],
            restart_count=pr_inspect["RestartCount"],
        )

    result = dict(
        mode="docker",
        dataset=manifest["dataset_name"],
        model_version=manifest["model_version"],
        platform=dict(
            docker_os=docker_info.get("OperatingSystem"),
            docker_arch=docker_info.get("Architecture"),
            docker_ncpu=docker_info.get("NCPU"),
            docker_mem_total_bytes=docker_info.get("MemTotal"),
            docker_server_version=docker_info.get("ServerVersion"),
        ),
        api_container=container_info,
        postgres_container=pg_info,
        prometheus_container=prom_info,
        seed=42,
        warmup=20,
        timeout_seconds=10,
        keepalive=True,
        startup_seconds=startup_seconds,
        model_load_ms=load_ms,
        first_ms=first_ms,
        peak_rss_bytes=peak_rss,
        peak_api_container_bytes=peak_container_bytes,
        peak_prometheus_container_bytes=peak_prom_container_bytes or None,
        peak_combined_container_bytes=peak_combined_bytes,
        system_swap_before_bytes=swap_before,
        system_swap_after_bytes=psutil.swap_memory().used,
        max_system_swap_growth_bytes=max_swap_growth,
        memory=checkpoints,
        scenarios=scenarios,
        concurrent_parity_requests=parity_n,
        access_log_redaction_verified=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output, json.dumps(examples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--container", type=str, default=None)
    parser.add_argument("--postgres-container", type=str, default=None)
    parser.add_argument("--prometheus-container", type=str, default=None)
    parser.add_argument("--startup-seconds", type=float, default=None)
    parser.add_argument("--max-concurrency", type=int, default=20)
    args = parser.parse_args()
    if args.base_url:
        if not args.container:
            parser.error("--container is required when --base-url is set")
        benchmark_docker(
            args.bundle_dir,
            args.output,
            args.base_url,
            args.container,
            args.postgres_container,
            args.prometheus_container,
            args.startup_seconds,
            args.max_concurrency,
        )
    else:
        benchmark(args.bundle_dir, args.output, args.max_concurrency)
