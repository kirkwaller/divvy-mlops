import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

URL = "http://localhost:8000/predict"

with open(ROOT / "examples" / "predict_request.json") as f:
    VALID_ROWS = json.load(f)["rows"]


def make_rows(n):
    return [
        VALID_ROWS[i % len(VALID_ROWS)]
        for i in range(n)
    ]


def send_request(rows):
    start = time.perf_counter()

    try:
        response = requests.post(
            URL,
            json={"rows": rows},
            timeout=120,
        )

        latency = (time.perf_counter() - start) * 1000

        success = (
            response.status_code == 200
            and len(response.json()["predictions"]) == len(rows)
        )

        return {
            "latency_ms": latency,
            "success": success,
            "status_code": response.status_code,
            "predictions": len(rows) if success else 0,
        }

    except (requests.RequestException, ValueError, KeyError, TypeError):
        return {
            "latency_ms": (time.perf_counter() - start) * 1000,
            "success": False,
            "status_code": None,
            "predictions": 0,
        }


def summarize(results, elapsed):
    df = pd.DataFrame(results)
    latencies = df.loc[df["success"], "latency_ms"]

    return {
        "requests": len(df),
        "successful_requests": int(df["success"].sum()),
        "failed_requests": int((~df["success"]).sum()),
        "success_rate_pct": df["success"].mean() * 100,
        "mean_latency_ms": latencies.mean(),
        "median_latency_ms": latencies.median(),
        "p95_latency_ms": latencies.quantile(0.95),
        "p99_latency_ms": latencies.quantile(0.99),
        "max_latency_ms": latencies.max(),
        "elapsed_seconds": elapsed,
        "requests_per_second": df["success"].sum() / elapsed,
        "predictions_per_second": df["predictions"].sum() / elapsed,
    }


def run_sequential(rows, n_requests):
    start = time.perf_counter()

    results = [
        send_request(rows)
        for _ in range(n_requests)
    ]

    elapsed = time.perf_counter() - start

    return summarize(results, elapsed)


def run_concurrent(rows, n_requests, workers):
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            executor.map(
                send_request,
                [rows] * n_requests,
            )
        )

    elapsed = time.perf_counter() - start

    return summarize(results, elapsed)


def main():
    print("Warming up API...")

    for _ in range(5):
        result = send_request(make_rows(1))
        assert result["success"], result

    # -------------------------------------------------
    # Experiment 1: Sequential response latency
    # -------------------------------------------------

    print("\nEXPERIMENT 1: RESPONSE LATENCY")
    print("=" * 65)

    latency = run_sequential(
        rows=make_rows(1),
        n_requests=100,
    )

    latency_df = pd.DataFrame([latency])

    latency_df.to_csv(
        REPORTS / "api_latency.csv",
        index=False,
    )

    print(latency_df.T.round(3).to_string(header=False))

    # -------------------------------------------------
    # Experiment 2: Batch scalability
    # -------------------------------------------------

    print("\nEXPERIMENT 2: BATCH SCALABILITY")
    print("=" * 65)

    batch_results = []

    for batch_size in [1, 10, 100, 1000, 10000]:
        print(f"Testing batch size: {batch_size}", flush=True)

        result = run_sequential(
            rows=make_rows(batch_size),
            n_requests=10,
        )

        result["batch_size"] = batch_size
        batch_results.append(result)

    batch_df = pd.DataFrame(batch_results)

    batch_df.to_csv(
        REPORTS / "api_batch_scalability.csv",
        index=False,
    )

    print(
        batch_df[
            [
                "batch_size",
                "mean_latency_ms",
                "p95_latency_ms",
                "predictions_per_second",
                "success_rate_pct",
            ]
        ].round(2).to_string(index=False)
    )

    # -------------------------------------------------
    # Experiment 3: Concurrent request load
    # -------------------------------------------------

    print("\nEXPERIMENT 3: CONCURRENT LOAD")
    print("=" * 65)

    concurrency_results = []

    for workers in [1, 5, 10, 20, 50]:
        print(f"Testing {workers} workers", flush=True)

        result = run_concurrent(
            rows=make_rows(1),
            n_requests=200,
            workers=workers,
        )

        result["concurrent_workers"] = workers
        concurrency_results.append(result)

    concurrency_df = pd.DataFrame(concurrency_results)

    concurrency_df.to_csv(
        REPORTS / "api_concurrent_load.csv",
        index=False,
    )

    print(
        concurrency_df[
            [
                "concurrent_workers",
                "mean_latency_ms",
                "p95_latency_ms",
                "p99_latency_ms",
                "requests_per_second",
                "success_rate_pct",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nAll benchmarks completed.")
    print(f"Results saved to: {REPORTS}")


if __name__ == "__main__":
    main()
