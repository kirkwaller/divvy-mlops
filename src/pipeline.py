"""
pipeline.py - Prefect flow: ingest -> split -> train (logged to MLflow).

Run from anywhere:   python src/pipeline.py

Each step calls the existing code (ingest.py, features.py, train.py), so the
scripts still work on their own. Ingest re-uses the downloads cached in
data/raw/, so re-running the flow does not download everything again.
"""
import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NONE

import ingest
from features import CUTOFF, build_features, load_hourly, split
from train import train


# DataFrames are passed between tasks, so turn off Prefect's input-hash caching
@task(cache_policy=NONE, retries=2, retry_delay_seconds=30)
def ingest_task() -> pd.DataFrame:
    """Download (or load cached) Divvy + weather data and build hourly.csv."""
    ingest.main()
    return load_hourly()


@task(cache_policy=NONE)
def split_task(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add calendar/lag features and split chronologically at cutoff."""
    train_df, test_df = split(build_features(df), cutoff)
    print(f"train: {train_df.shape}  test: {test_df.shape}")
    return train_df, test_df


@task(cache_policy=NONE)
def train_task(train_df: pd.DataFrame, test_df: pd.DataFrame, cutoff: str) -> dict:
    """Train XGBoost, log params/metrics/model to MLflow."""
    return train(train_df, test_df, cutoff=cutoff, run_name="prefect-pipeline")


@flow(name="divvy_training_pipeline", log_prints=True)
def divvy_training_pipeline(cutoff: str = CUTOFF) -> dict:
    df = ingest_task()
    train_df, test_df = split_task(df, cutoff)
    result = train_task(train_df, test_df, cutoff)
    print(f"Run ID: {result['run_id']}")
    print(f"Test MAE: {result['mae']:.1f}   RMSE: {result['rmse']:.1f}")
    return result


if __name__ == "__main__":
    divvy_training_pipeline()
