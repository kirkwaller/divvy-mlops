"""
validate.py - Data validation gate that runs BEFORE retraining.

Run from anywhere:   python src/validate.py                       (newest 3 months)
                     python src/validate.py --start 2026-08-01 --end 2026-11-01
Used by:             pipeline.py (training flow stops if validation fails; the
                     monitoring flow will not start a retrain on invalid data)
                     scenarios.py (S3/S4: the sensor faults are caught here)

Why: retraining on corrupt inputs teaches the model the fault (see DECISIONS.md,
D22, S3/S4). The retrain rule in monitor.py can only say "the model got worse";
this gate says whether the data is fit to learn from.

Checks on the whole hourly table (structure)
  schema        all columns present, no missing values
  continuity    hourly timestamps, no duplicates, no gaps
  rides         non-negative whole numbers; no outage (a run of zero-ride hours
                longer than MAX_ZERO_RIDE_RUN; the real data never exceeds 2)
  ranges        weather values inside physically possible limits

Checks on the window being validated (statistics, vs the same window 52 weeks
earlier, the same reference the drift monitor uses; skipped if there is no year
of history)
  stuck sensor      a weather column that never changes
  precipitation     share of dry hours collapsing (rain "stuck on" / offset);
                    real windows keep 77-92% dry hours
  mean shift        window mean differs from the reference by more than
                    MEAN_SHIFT_SD reference standard deviations (a calibration or
                    offset fault). Real year-over-year shifts of 3-month windows
                    were at most 0.42 SD; the -10 C test fault is 1.54 SD.

Not checked on purpose: the level of rides. A 30% drop in rides may be real
(demand shock, S5) and is handled by drift monitoring + retraining.
"""
import argparse
from dataclasses import dataclass, field

import pandas as pd

from features import TARGET, WEATHER_COLS, load_hourly

# ---- Config -----------------------------------------------------------------
REQUIRED_COLS = ["time", TARGET] + WEATHER_COLS
PHYSICAL_RANGES = {            # (min, max) a real reading can take in Chicago
    "temperature_2m": (-45.0, 45.0),        # deg C
    "precipitation": (0.0, 100.0),          # mm per hour
    "wind_speed_10m": (0.0, 150.0),         # km/h
    "relative_humidity_2m": (0.0, 100.0),   # %
}
MAX_ZERO_RIDE_RUN = 12         # hours; longest run in the real data is 2
MEAN_SHIFT_SD = 1.0            # vs max natural 0.42 (and 1.54 for the -10 C fault)
DRY_SHARE_MIN_RATIO = 0.5      # window dry share must stay above half of the reference's
MIN_STUCK_HOURS = 48           # need this many hours before "never changes" means anything
REFERENCE_OFFSET = pd.Timedelta(days=364)   # same weekday, one year earlier
DEFAULT_WINDOW_HOURS = 2208    # ~3 months, the newest data


class DataValidationError(ValueError):
    """Raised when data is not fit for training."""


@dataclass
class ValidationResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)   # things skipped, not failures

    def __str__(self) -> str:
        head = "PASS" if self.ok else "FAIL"
        return head + ("" if self.ok else ": " + "; ".join(self.issues))

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise DataValidationError("; ".join(self.issues))


def _max_run(mask: pd.Series) -> int:
    """Longest run of consecutive True values."""
    if not mask.any():
        return 0
    groups = (mask != mask.shift()).cumsum()
    return int(mask.groupby(groups).sum().max())


def validate_hourly(df: pd.DataFrame, start=None, end=None) -> ValidationResult:
    """Validate the hourly table; statistical checks apply to [start, end)
    (default: the newest ~3 months)."""
    issues, notes = [], []

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return ValidationResult(False, [f"missing columns: {missing}"])
    df = df[REQUIRED_COLS].sort_values("time").reset_index(drop=True)

    # ---- structure (whole table) ----
    nulls = df.isna().sum()
    if nulls.any():
        issues.append("missing values: " + ", ".join(f"{c}={n}" for c, n in nulls[nulls > 0].items()))
    if df["time"].duplicated().any():
        issues.append(f"{int(df['time'].duplicated().sum())} duplicate timestamps")
    expected_hours = int((df["time"].max() - df["time"].min()) / pd.Timedelta(hours=1)) + 1
    gaps = expected_hours - df["time"].nunique()
    if gaps > 0:
        issues.append(f"{gaps} missing hours in the timeline")

    rides = df[TARGET]
    if (rides < 0).any():
        issues.append(f"{int((rides < 0).sum())} negative ride counts")
    if (rides.dropna() % 1 != 0).any():
        issues.append("non-integer ride counts")
    run = _max_run(rides == 0)
    if run > MAX_ZERO_RIDE_RUN:
        issues.append(f"{run} consecutive hours with zero rides (> {MAX_ZERO_RIDE_RUN}): ingest outage?")

    for col, (lo, hi) in PHYSICAL_RANGES.items():
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if bad:
            issues.append(f"{col}: {bad} values outside [{lo}, {hi}]")

    # ---- statistics (window vs same window a year earlier) ----
    end = pd.Timestamp(end) if end is not None else df["time"].max() + pd.Timedelta(hours=1)
    start = pd.Timestamp(start) if start is not None else end - pd.Timedelta(hours=DEFAULT_WINDOW_HOURS)
    cur = df[(df["time"] >= start) & (df["time"] < end)]
    if cur.empty:
        issues.append(f"no data between {start} and {end}")
        return ValidationResult(False, issues, notes)

    if len(cur) >= MIN_STUCK_HOURS:
        for col in WEATHER_COLS:
            if cur[col].nunique() == 1:
                issues.append(f"{col} never changes in the window (stuck sensor)")

    ref = df[(df["time"] >= start - REFERENCE_OFFSET) & (df["time"] < end - REFERENCE_OFFSET)]
    if len(ref) < 0.9 * len(cur):
        notes.append("no year of history for this window: statistical checks skipped")
    else:
        dry_cur, dry_ref = (cur["precipitation"] == 0).mean(), (ref["precipitation"] == 0).mean()
        if dry_ref > 0 and dry_cur < DRY_SHARE_MIN_RATIO * dry_ref:
            issues.append(f"precipitation: only {dry_cur:.0%} dry hours vs {dry_ref:.0%} a year earlier "
                          "(rain stuck on / offset)")
        for col in WEATHER_COLS:
            sd = ref[col].std()
            if not sd > 0:
                continue
            shift = (cur[col].mean() - ref[col].mean()) / sd
            if abs(shift) > MEAN_SHIFT_SD:
                issues.append(f"{col}: window mean {cur[col].mean():.2f} vs {ref[col].mean():.2f} a year "
                              f"earlier ({shift:+.2f} SD, limit {MEAN_SHIFT_SD})")

    return ValidationResult(not issues, issues, notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    result = validate_hourly(load_hourly(), args.start, args.end)
    print(result)
    for n in result.notes:
        print("  note:", n)
    raise SystemExit(0 if result.ok else 1)
