"""
features.py - Feature engineering, train/test split and metrics.

Same logic as notebooks/split_baseline.ipynb, moved into a module so that
train.py and pipeline.py can import it instead of copying it.

Input:   data/processed/hourly.csv   (made by src/ingest.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---- Config -----------------------------------------------------------------
CUTOFF = "2026-08-01"  # chronological split: train before, test on/after
TARGET = "rides"

WEATHER_COLS = ["temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m"]
CALENDAR_COLS = ["hour", "day_of_week", "month", "is_weekend"]
LAG_COLS = ["lag_24", "lag_168"]
FEATURES = CALENDAR_COLS + LAG_COLS + WEATHER_COLS

# ---- Paths (relative to repo root, so it works on any computer) ---------------
ROOT = Path(__file__).resolve().parents[1]
HOURLY_PATH = ROOT / "data" / "processed" / "hourly.csv"


def load_hourly(path: Path = HOURLY_PATH) -> pd.DataFrame:
    """Read the hourly table written by ingest.py."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python src/ingest.py` first")
    return pd.read_csv(path, parse_dates=["time"])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and lag features. Drops the first 168 hours (no lag_168)."""
    feat = df[["time", TARGET] + WEATHER_COLS].copy()

    # Calendar features
    feat["hour"] = feat["time"].dt.hour
    feat["day_of_week"] = feat["time"].dt.day_of_week
    feat["month"] = feat["time"].dt.month
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)

    # Past-demand features (computed on the full timeline, so they are valid for the test set too)
    feat["lag_24"] = feat[TARGET].shift(24)
    feat["lag_168"] = feat[TARGET].shift(168)

    return feat.dropna().reset_index(drop=True)


def split(feat: pd.DataFrame, cutoff: str = CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: everything before cutoff is train, the rest is test."""
    cutoff = pd.Timestamp(cutoff)
    train = feat[feat["time"] < cutoff].copy()
    test = feat[feat["time"] >= cutoff].copy()
    return train, test


# ---- Metrics ------------------------------------------------------------------
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


if __name__ == "__main__":
    train, test = split(build_features(load_hourly()))
    print("train:", train.shape, train["time"].min(), "->", train["time"].max())
    print("test: ", test.shape, test["time"].min(), "->", test["time"].max())
