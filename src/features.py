"""
features.py - Feature engineering, train/test split and metrics.

Same logic as notebooks/split_baseline.ipynb, moved into a module so that
train.py and pipeline.py can import it instead of copying it.

Input:   data/processed/hourly.csv   (made by src/ingest.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# ---- Config -----------------------------------------------------------------
CUTOFF = "2026-08-01"  # chronological split: train before, test on/after
TARGET = "rides"

WEATHER_COLS = ["temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m"]
CALENDAR_COLS = ["hour", "day_of_week", "month", "is_weekend"]
LAG_COLS = ["lag_24", "lag_168"]
FEATURES = CALENDAR_COLS + LAG_COLS + WEATHER_COLS  # teammate's original 10 features

# Extra feature groups tried in src/tune.py (see DECISIONS.md for which were kept).
# Every lag is >= 24 hours, so all of them are known when forecasting the next day.
FEATURE_GROUPS = {
    "holiday": ["is_holiday"],
    "rolling": ["roll24_lag24", "roll168_lag24", "same_hour_4wk"],
    "cyclical": ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "interaction": ["hour_x_weekend"],
}
ALL_FEATURES = FEATURES + [c for cols in FEATURE_GROUPS.values() for c in cols]

# ---- Paths (relative to repo root, so it works on any computer) ---------------
ROOT = Path(__file__).resolve().parents[1]
HOURLY_PATH = ROOT / "data" / "processed" / "hourly.csv"


def load_hourly(path: Path = HOURLY_PATH) -> pd.DataFrame:
    """Read the hourly table written by ingest.py."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python src/ingest.py` first")
    return pd.read_csv(path, parse_dates=["time"])


def build_features(df: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """Add calendar, lag and extra features, then drop rows missing any of `features`.

    With the original FEATURES this drops the first 168 hours (no lag_168).
    Pass ALL_FEATURES to get the rows where every candidate feature exists
    (first 672 hours dropped), which is what tune.py uses so that every feature
    set is compared on exactly the same rows.
    """
    feat = df[["time", TARGET] + WEATHER_COLS].copy()
    rides = feat[TARGET]

    # Calendar features
    feat["hour"] = feat["time"].dt.hour
    feat["day_of_week"] = feat["time"].dt.day_of_week
    feat["month"] = feat["time"].dt.month
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)

    # Past-demand features (computed on the full timeline, so they are valid for the test set too)
    feat["lag_24"] = rides.shift(24)
    feat["lag_168"] = rides.shift(168)

    # Holidays (US federal calendar; Divvy demand looks like a weekend on these days)
    holidays = USFederalHolidayCalendar().holidays(feat["time"].min(), feat["time"].max())
    feat["is_holiday"] = feat["time"].dt.normalize().isin(holidays).astype(int)

    # Smoothed recent demand, all ending 24h back so they are known a day ahead
    lagged = rides.shift(24)
    feat["roll24_lag24"] = lagged.rolling(24).mean()     # average of the previous full day
    feat["roll168_lag24"] = lagged.rolling(168).mean()   # average of the previous week
    feat["same_hour_4wk"] = sum(rides.shift(168 * k) for k in range(1, 5)) / 4

    # Cyclical encodings (hour 23 is next to hour 0, December next to January)
    for col, name, period in [("hour", "hour", 24), ("day_of_week", "dow", 7), ("month", "month", 12)]:
        feat[f"{name}_sin"] = np.sin(2 * np.pi * feat[col] / period)
        feat[f"{name}_cos"] = np.cos(2 * np.pi * feat[col] / period)

    # Weekday and weekend have different daily shapes (commute peaks vs midday peak)
    feat["hour_x_weekend"] = feat["hour"] + 24 * feat["is_weekend"]

    return feat.dropna(subset=features + [TARGET]).reset_index(drop=True)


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


def wape(y, p) -> float:
    """Weighted absolute percentage error = total absolute error / total actual rides.
    Unlike MAE it is comparable between busy summer and quiet winter windows."""
    return float(np.sum(np.abs(np.asarray(y) - np.asarray(p))) / np.sum(np.asarray(y)))


if __name__ == "__main__":
    train, test = split(build_features(load_hourly()))
    print("train:", train.shape, train["time"].min(), "->", train["time"].max())
    print("test: ", test.shape, test["time"].min(), "->", test["time"].max())
