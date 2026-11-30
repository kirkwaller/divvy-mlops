"""
ingest.py - Download Divvy trip data + Open-Meteo weather, build one hourly table.

Run from anywhere:   python src/ingest.py
Output:              data/processed/hourly.csv

Downloads are cached in data/raw/, so re-running does not re-download anything.
To force a fresh download, delete the files in data/raw/.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

# ---- Config -----------------------------------------------------------------
START_MONTH = "2024-11"
END_MONTH = "2026-10"
LAT, LON = 41.88, -87.63  # Chicago
TIMEZONE = "America/Chicago"
WEATHER_VARS = "temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m"

DIVVY_URL = "https://divvy-tripdata.s3.amazonaws.com/{ym}-divvy-tripdata.zip"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

# ---- Paths (relative to repo root, so it works on any computer) ---------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def month_list(start: str, end: str) -> list[str]:
    """['2024-11', ...] -> ['202411', ...]"""
    return [p.strftime("%Y%m") for p in pd.period_range(start, end, freq="M")]


def download_divvy_zip(ym: str) -> Path:
    """Download one monthly zip into data/raw/ unless it is already there."""
    dest = RAW_DIR / f"{ym}-divvy-tripdata.zip"
    if dest.exists():
        print(f"  {ym}: cached")
        return dest

    print(f"  {ym}: downloading...")
    tmp = dest.with_suffix(".zip.part")
    with requests.get(DIVVY_URL.format(ym=ym), stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    tmp.rename(dest)  # only a complete download gets the real name
    return dest


def hourly_counts_from_zip(zip_path: Path) -> pd.Series:
    """Read started_at from the CSV inside a zip and return rides per hour."""
    with zipfile.ZipFile(zip_path) as z:
        csv_names = [
            n for n in z.namelist()
            if n.lower().endswith(".csv") and not n.startswith("__MACOSX")
        ]
        if not csv_names:
            raise ValueError(f"No CSV found in {zip_path.name}")
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(f, usecols=["started_at"])

    ts = pd.to_datetime(df["started_at"], errors="coerce")
    bad = ts.isna().sum()
    if bad:
        print(f"    warning: {bad} unparseable timestamps in {zip_path.name}")
    ts = ts.dropna()
    return ts.dt.floor("h").value_counts()


def load_rides() -> pd.DataFrame:
    """Hourly ride counts for every month, with empty hours filled as 0."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Divvy trip data:")
    parts = []
    for ym in month_list(START_MONTH, END_MONTH):
        zip_path = download_divvy_zip(ym)
        parts.append(hourly_counts_from_zip(zip_path))

    counts = pd.concat(parts).groupby(level=0).sum()

    full_range = pd.date_range(
        start=f"{START_MONTH}-01 00:00",
        end=pd.Period(END_MONTH, freq="M").end_time.floor("h"),
        freq="h",
    )
    counts = counts.reindex(full_range, fill_value=0)
    out = counts.rename("rides").rename_axis("time").reset_index()
    return out


def load_weather() -> pd.DataFrame:
    """Hourly weather for the whole range, cached to data/raw/weather.csv."""
    cache = RAW_DIR / "weather.csv"
    if cache.exists():
        print("Weather: cached")
        return pd.read_csv(cache, parse_dates=["time"])

    print("Weather: downloading from Open-Meteo...")
    start = f"{START_MONTH}-01"
    end = pd.Period(END_MONTH, freq="M").end_time.strftime("%Y-%m-%d")
    r = requests.get(
        WEATHER_URL,
        params={
            "latitude": LAT, "longitude": LON,
            "start_date": start, "end_date": end,
            "hourly": WEATHER_VARS, "timezone": TIMEZONE,
        },
        timeout=120,
    )
    r.raise_for_status()
    weather = pd.DataFrame(r.json()["hourly"])
    weather["time"] = pd.to_datetime(weather["time"])
    weather.to_csv(cache, index=False)
    return weather


def main() -> None:
    rides = load_rides()
    weather = load_weather()

    merged = rides.merge(weather, on="time", how="left")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "hourly.csv"
    merged.to_csv(out_path, index=False)

    print("\nDone.")
    print("Saved to:", out_path)
    print("Shape:", merged.shape)
    print("Date range:", merged["time"].min(), "->", merged["time"].max())
    print("Total rides:", int(merged["rides"].sum()))
    print("Missing values per column:")
    print(merged.isna().sum())


if __name__ == "__main__":
    main()
