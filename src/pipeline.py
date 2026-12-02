"""
pipeline.py - Prefect flows: training (ingest -> split -> train/register -> monitor)
and monitoring (monitor -> retrain if the rule fires).

Run once:            python src/pipeline.py               (training flow)
                     python src/pipeline.py monitor       (monitoring flow)
Run on a schedule:   python src/pipeline.py serve
                     Keeps a process running that executes
                       divvy-monthly-retrain   at 06:00 on the 8th of every month
                       divvy-weekly-monitor    at 07:00 every Monday
                     (Divvy publishes last month's trips in the first week of the month.)
                     Needs a Prefect server/API for the UI: `prefect server start` in
                     another terminal, or leave it to the temporary local server.

Each step calls the existing code (ingest.py, features.py, train.py, monitor.py),
so the scripts still work on their own. Ingest re-uses the downloads cached in
data/raw/, so re-running the flow does not download everything again.
"""
import sys

import pandas as pd
from prefect import flow, serve, task
from prefect.cache_policies import NONE

import ingest
import monitor
from features import CUTOFF, build_features, load_hourly, split
from train import MODEL_SPEC, train

# ---- Config -----------------------------------------------------------------
TEST_END = "2026-11-01"   # end of the data we have (Oct 2026)
RETRAIN_CRON = "0 6 8 * *"
MONITOR_CRON = "0 7 * * 1"


# DataFrames are passed between tasks, so turn off Prefect's input-hash caching
@task(cache_policy=NONE, retries=2, retry_delay_seconds=30)
def ingest_task() -> pd.DataFrame:
    """Download (or load cached) Divvy + weather data and build hourly.csv."""
    ingest.main()
    return load_hourly()


@task(cache_policy=NONE)
def split_task(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add features and split chronologically at cutoff."""
    train_df, test_df = split(build_features(df, MODEL_SPEC["features"]), cutoff)
    print(f"train: {train_df.shape}  test: {test_df.shape}")
    return train_df, test_df


@task(cache_policy=NONE)
def train_task(train_df: pd.DataFrame, test_df: pd.DataFrame, cutoff: str) -> dict:
    """Train, log to MLflow, register, champion/challenger."""
    return train(train_df, test_df, cutoff=cutoff, run_name="prefect-pipeline", register=True)


@task(cache_policy=NONE)
def monitor_task(start: str, end: str, name: str) -> dict:
    """Evidently drift + performance check of the champion, retrain decision."""
    return monitor.main(start, end, name)


@flow(name="divvy_training_pipeline", log_prints=True)
def divvy_training_pipeline(cutoff: str = CUTOFF) -> dict:
    df = ingest_task()
    train_df, test_df = split_task(df, cutoff)
    result = train_task(train_df, test_df, cutoff)
    print(f"Run ID: {result['run_id']}  promoted: {result['promoted']}")
    print(f"Test MAE: {result['mae']:.1f}   RMSE: {result['rmse']:.1f}")
    check = monitor_task(cutoff, TEST_END, "pipeline-post-train")
    result["monitor"] = {k: check[k] for k in ["mae", "wape", "drift_share", "retrain", "reason"]}
    return result


@flow(name="divvy_monitoring", log_prints=True)
def divvy_monitoring(start: str = CUTOFF, end: str = TEST_END, cutoff: str = CUTOFF) -> dict:
    """Monitor the champion on [start, end); run the training flow if the rule fires."""
    check = monitor_task(start, end, "scheduled-monitor")
    print(f"Retrain: {check['retrain']} ({check['reason']})")
    if check["retrain"]:
        divvy_training_pipeline(cutoff)
    return check


def serve_schedules() -> None:
    serve(
        divvy_training_pipeline.to_deployment(name="divvy-monthly-retrain", cron=RETRAIN_CRON),
        divvy_monitoring.to_deployment(name="divvy-weekly-monitor", cron=MONITOR_CRON),
    )


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    {"train": divvy_training_pipeline, "monitor": divvy_monitoring, "serve": serve_schedules}[command]()
