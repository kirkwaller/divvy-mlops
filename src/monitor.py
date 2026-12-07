"""
monitor.py - Data drift + performance monitoring with Evidently, and the retrain rule.

Run from anywhere:   python src/monitor.py                       (champion on the test window)
                     python src/monitor.py --start 2026-09-01 --end 2026-11-01
Output:              reports/monitoring/<name>.html     (Evidently report)
                     MLflow experiment "divvy-demand-monitoring" (summary metrics + report)

How it works (same approach as ../cancer_drift_monitoring, adapted to time series)
  current    the window being monitored, with the model's predictions and actuals
             (actual rides are known an hour later, so performance can be measured
             directly instead of guessed from drift)
  reference  the SAME calendar window 52 weeks earlier (364 days keeps weekdays
             aligned), scored by the same model. Comparing against last year's
             same season stops normal seasonality (summer -> fall) from being
             flagged as drift. If there is not a year of history, the 3 months
             right before the window are used instead.
  drift      Evidently DataDriftPreset on weather + demand-lag features and a
             ValueDrift on the prediction. Calendar features are not monitored:
             they change with every window by construction.
  retrain    see retrain_decision(): fires on error degradation, on the model
             losing to the naive same-hour-last-week forecast, or on broad input
             drift that also shifts the predictions. Input drift alone only
             raises drift_alert.
  expected   the WAPE the error rule compares against is seasonal: the model's
             out-of-sample WAPE for the calendar months in the window (stored with
             the model at training time, see train.seasonal_wape_table)
  gate       a retrain only goes ahead if validate.py passes on the window's
             data; otherwise action = "blocked" and a human fixes the data first.
"""
import argparse
import json
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset, RegressionPreset

from features import (
    ALL_FEATURES, ROOT, TARGET, WEATHER_COLS,
    build_features, load_hourly, mae, rmse, wape,
)
from validate import ValidationResult, validate_hourly
from train import ARTIFACT_DIR, CHAMPION_ALIAS, MODEL_NAME, setup_mlflow

warnings.filterwarnings("ignore")

# ---- Config -----------------------------------------------------------------
MONITORING_EXPERIMENT = "divvy-demand-monitoring"
PRED = "prediction"
DEMAND_COLS = ["lag_24", "lag_168", "roll24_lag24", "roll168_lag24", "same_hour_4wk"]
REFERENCE_OFFSET = pd.Timedelta(days=364)   # same weekday, one year earlier
FALLBACK_HOURS = 2208                        # ~3 months before the window

# Retrain rule thresholds (see DECISIONS.md)
WAPE_TOLERANCE = 1.25    # current WAPE > 1.25 x the WAPE the champion had at promotion
DRIFT_SHARE_MAX = 0.5    # half or more of the monitored columns drifted (Evidently default
                         # per-column test: normed Wasserstein distance >= 0.1)

# ---- Paths --------------------------------------------------------------------
REPORTS_DIR = ROOT / "reports" / "monitoring"


def reference_window(feat: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Same window a year earlier, or the 3 months before `start` if that is not available."""
    ref = feat[(feat["time"] >= start - REFERENCE_OFFSET) & (feat["time"] < end - REFERENCE_OFFSET)]
    if len(ref) >= 0.9 * ((end - start) / pd.Timedelta(hours=1)):
        return ref.copy()
    return feat[feat["time"] < start].tail(FALLBACK_HOURS).copy()


def seasonal_expected_wape(seasonal: dict | None, window: pd.DataFrame, fallback: float) -> float:
    """Expected WAPE for a window: the per-month expected WAPE, weighted by each
    month's actual rides (WAPE is total error / total rides, so this is exact).
    Falls back to `fallback` (the single WAPE at promotion) when the table is
    missing or does not cover a month in the window."""
    if not seasonal:
        return fallback
    table = {int(m): float(w) for m, w in seasonal.items()}
    rides = window.groupby(window["time"].dt.month)[TARGET].sum()
    if rides.sum() <= 0 or not set(rides.index) <= set(table):
        return fallback
    return float(sum(table[m] * r for m, r in rides.items()) / rides.sum())


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
                 html_path: Path) -> dict:
    """Run Evidently; return {column: {"score", "method", "threshold", "drifted"}}."""
    cols = columns + [TARGET, PRED]
    definition = DataDefinition(numerical_columns=cols,
                                regression=[Regression(target=TARGET, prediction=PRED)])
    snap = Report([DataDriftPreset(columns=columns), ValueDrift(column=PRED), RegressionPreset()]).run(
        current_data=Dataset.from_pandas(current[cols], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[cols], data_definition=definition),
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snap.save_html(str(html_path))

    out = {}
    for m in snap.dict()["metrics"]:
        name = m["metric_name"]
        if not name.startswith("ValueDrift("):
            continue
        p = dict(kv.split("=", 1) for kv in name[len("ValueDrift("):-1].split(","))
        score, threshold = float(m["value"]), float(p["threshold"])
        # p-value tests drift when small; distance tests (Wasserstein etc.) when large
        drifted = score < threshold if "p_value" in p.get("method", "") or p.get("method") in (
            "K-S p_value", "chi-square p_value", "Z-test p_value") else score >= threshold
        out[p["column"]] = {"score": score, "method": p.get("method", ""),
                            "threshold": threshold, "drifted": drifted}
    return out


def retrain_decision(cur_wape: float, ref_wape: float, cur_mae: float, naive_mae: float,
                     drift_share: float, prediction_drift: bool) -> tuple[bool, str]:
    """The retrain rule. Any one condition fires it.

    Input drift alone does NOT retrain: weather and ridership legitimately differ
    year to year (2026 fall was wetter and busier than 2025) without hurting the
    model. Drift only counts when it is broad AND moves the model's predictions.
    Because actual rides arrive an hour later, error is measured directly and is
    the main signal.
    """
    reasons = []
    if cur_wape > WAPE_TOLERANCE * ref_wape:
        reasons.append(f"WAPE {cur_wape:.3f} > {WAPE_TOLERANCE} x expected {ref_wape:.3f}")
    if cur_mae >= naive_mae:
        reasons.append(f"MAE {cur_mae:.1f} >= naive same-hour-last-week {naive_mae:.1f}")
    if drift_share >= DRIFT_SHARE_MAX and prediction_drift:
        reasons.append(f"drift share {drift_share:.2f} >= {DRIFT_SHARE_MAX} and prediction drift")
    return bool(reasons), "; ".join(reasons) or "no trigger"


def monitor(predict, current: pd.DataFrame, reference: pd.DataFrame, features: list[str],
            name: str, ref_wape: float, log_to_mlflow: bool = True,
            seasonal_wape: dict | None = None,
            validation: ValidationResult | None = None) -> dict:
    """Score current + reference with `predict`, run drift + performance checks, decide on retraining.

    predict:        function(DataFrame of features) -> predictions
    ref_wape:       WAPE the model had when it was promoted; the expected error level
                    when there is no seasonal table
    seasonal_wape:  {month: expected WAPE}; the expected level for this window is
                    taken from the months it covers
    validation:     result of validate.validate_hourly on the window's data. If it
                    failed, a retrain is blocked (action = "blocked").
    """
    current = current.assign(**{PRED: np.clip(predict(current[features]), 0, None)})
    reference = reference.assign(**{PRED: np.clip(predict(reference[features]), 0, None)})
    columns = [c for c in WEATHER_COLS + DEMAND_COLS if c in features]

    drift = drift_report(reference, current, columns, REPORTS_DIR / f"{name}.html")
    feature_drift = {c: d for c, d in drift.items() if c in columns}
    drift_share = float(np.mean([d["drifted"] for d in feature_drift.values()]))

    y = current[TARGET]
    expected_wape = seasonal_expected_wape(seasonal_wape, current, ref_wape)
    result = {
        "name": name,
        "window": f"{current['time'].min():%Y-%m-%d} -> {current['time'].max():%Y-%m-%d}",
        "reference": f"{reference['time'].min():%Y-%m-%d} -> {reference['time'].max():%Y-%m-%d}",
        "mae": mae(y, current[PRED]),
        "rmse": rmse(y, current[PRED]),
        "wape": wape(y, current[PRED]),
        "expected_wape": expected_wape,
        "naive_mae": mae(y, current["lag_168"]),
        "drift_share": drift_share,
        "drifted_columns": ", ".join(c for c, d in feature_drift.items() if d["drifted"]) or "-",
        "prediction_drift": drift.get(PRED, {}).get("drifted", False),
        "report": str((REPORTS_DIR / f"{name}.html").relative_to(ROOT)),
    }
    result["drift_alert"] = drift_share >= DRIFT_SHARE_MAX   # logged for a human, no retrain by itself
    result["retrain"], result["reason"] = retrain_decision(
        result["wape"], expected_wape, result["mae"], result["naive_mae"], drift_share,
        result["prediction_drift"])
    result["validation_ok"] = validation.ok if validation else None
    result["validation_issues"] = "; ".join(validation.issues) if validation else "not run"
    if not result["retrain"]:
        result["action"] = "none"
    elif validation is not None and not validation.ok:
        result["action"] = "blocked"      # fix the data first; retraining would learn the fault
    else:
        result["action"] = "retrain"

    if log_to_mlflow:
        setup_mlflow()
        if mlflow.get_experiment_by_name(MONITORING_EXPERIMENT) is None:
            mlflow.create_experiment(MONITORING_EXPERIMENT, artifact_location=ARTIFACT_DIR.as_uri())
        mlflow.set_experiment(MONITORING_EXPERIMENT)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"window": result["window"], "reference": result["reference"],
                               "expected_wape": round(expected_wape, 4), "wape_tolerance": WAPE_TOLERANCE,
                               "drift_share_max": DRIFT_SHARE_MAX})
            mlflow.log_metrics({k: float(result[k]) for k in
                                ["mae", "rmse", "wape", "expected_wape", "naive_mae", "drift_share"]}
                               | {"retrain": float(result["retrain"]),
                                  "validation_ok": float(bool(result["validation_ok"])),
                                  "drift_alert": float(result["drift_alert"]),
                                  "prediction_drift": float(result["prediction_drift"])}
                               | {f"drift_{c}": d["score"] for c, d in drift.items()})
            mlflow.set_tags({"retrain_reason": result["reason"], "action": result["action"],
                             "validation_issues": result["validation_issues"][:5000],
                             "drifted_columns": result["drifted_columns"]})
            mlflow.log_artifact(str(REPORTS_DIR / f"{name}.html"))
        mlflow.set_experiment("divvy-demand")
    return result


def load_champion():
    """(predict function, feature list, WAPE at promotion, seasonal WAPE table) for the champion."""
    setup_mlflow()
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    features = model.metadata.get_input_schema().input_names()
    ref_wape = float(version.tags["test_wape"])
    seasonal = json.loads(version.tags["seasonal_wape"]) if "seasonal_wape" in version.tags else None
    return (lambda X: model.predict(X.astype("float64"))), features, ref_wape, seasonal


def main(start: str, end: str, name: str) -> dict:
    predict, features, ref_wape, seasonal = load_champion()
    hourly = load_hourly()
    feat = build_features(hourly, ALL_FEATURES)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    validation = validate_hourly(hourly, start, end)
    current = feat[(feat["time"] >= start) & (feat["time"] < end)]
    if current.empty:
        raise SystemExit(f"no data between {start} and {end}")
    result = monitor(predict, current, reference_window(feat, start, end), features, name, ref_wape,
                     seasonal_wape=seasonal, validation=validation)
    for k, v in result.items():
        print(f"  {k:17s} {v}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-08-01")
    parser.add_argument("--end", default="2026-11-01")
    parser.add_argument("--name", default="champion-latest")
    args = parser.parse_args()
    main(args.start, args.end, args.name)
