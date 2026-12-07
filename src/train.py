"""
train.py - Train the hourly demand model and log the run to MLflow.

Run from anywhere:   python src/train.py              (train + log)
                     python src/train.py --register   (also register, champion/challenger)
Needs:               data/processed/hourly.csv   (run src/ingest.py first)
Tracking:            mlflow.db (SQLite) at the repo root, model files in ./mlruns.
                     Set MLFLOW_TRACKING_URI to log somewhere else.
View runs:           cd to the repo root, then run `mlflow ui`
                     (MLflow 3 no longer accepts a plain ./mlruns folder as the
                     tracking store, so run info lives in mlflow.db)

The model is described by a "spec" dict (model kind, objective, log target,
hyperparameters, features). MODEL_SPEC below is the winner of src/tune.py;
BASELINE_SPEC is the teammate's FLAML config, kept for comparison.
See DECISIONS.md for how the winner was picked.
"""
import argparse
import json
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from features import (
    CUTOFF, FEATURES, ROOT, TARGET,
    build_features, load_hourly, mae, rmse, split, wape,
)

# ---- Config -----------------------------------------------------------------
EXPERIMENT_NAME = "divvy-demand"
MODEL_NAME = "divvy-demand"          # name in the MLflow Model Registry
CHAMPION_ALIAS = "champion"
DEFAULT_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
ARTIFACT_DIR = ROOT / "mlruns"
# MLflow 3 saves sklearn models with skops (safer than pickle) and refuses
# classes it doesn't know; these are the only extra ones our models contain.
SKOPS_TRUSTED_TYPES = [
    "xgboost.core.Booster", "xgboost.sklearn.XGBRegressor",
    "lightgbm.basic.Booster", "lightgbm.sklearn.LGBMRegressor",
    "numpy.log1p", "numpy.expm1",
]

# Teammate's model: best config FLAML's AutoML found in notebooks/split_baseline.ipynb
BASELINE_SPEC = {
    "kind": "xgboost",
    "objective": "squared",
    "log_target": False,
    "features": FEATURES,
    "params": {
        "n_estimators": 8355,
        "max_leaves": 10,
        "min_child_weight": 0.00575016326756851,
        "learning_rate": 0.031919794114496795,
        "subsample": 0.881858057271431,
        "colsample_bylevel": 0.8119424845688562,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0009765625,
        "reg_lambda": 7.331473550077896,
    },
}

# Winner of src/tune.py (Optuna trial 12, see reports/tuning_results.csv and DECISIONS.md)
#   CV MAE 111.9 vs 120.6 for BASELINE_SPEC; test MAE 181.8 vs 199.0
MODEL_SPEC = {
    "kind": "xgboost",
    "objective": "absolute",   # train on MAE directly
    "log_target": True,        # ... of log1p(rides)
    "features": FEATURES + ["is_holiday",
                            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "params": {
        "n_estimators": 3440,
        "learning_rate": 0.03857141650144258,
        "max_leaves": 15,
        "min_child_weight": 0.08699555805540836,
        "subsample": 0.6264377331078641,
        "colsample_bytree": 0.9823799651512817,
        "reg_alpha": 0.002198092712138573,
        "reg_lambda": 6.669036856468596,
    },
}


# ---- Model building -----------------------------------------------------------
def make_model(spec: dict):
    """Build an unfitted regressor from a spec."""
    params = dict(spec["params"])
    log = spec.get("log_target", False)
    objective = spec.get("objective", "squared")

    if spec["kind"] == "xgboost":
        xgb_objective = {
            "squared": "reg:squarederror",
            "absolute": "reg:absoluteerror",
            "huber": "reg:pseudohubererror",
        }[objective]
        if objective == "huber":
            params.setdefault("huber_slope", 0.5 if log else 100.0)
        model = XGBRegressor(
            objective=xgb_objective,
            # How FLAML runs XGBoost when it tunes max_leaves
            max_depth=0, grow_policy="lossguide", tree_method="hist",
            random_state=42, n_jobs=-1, **params,
        )
    elif spec["kind"] == "lightgbm":
        lgb_objective = {"squared": "l2", "absolute": "l1", "huber": "huber"}[objective]
        if objective == "huber":
            params.setdefault("alpha", 0.5 if log else 100.0)
        model = LGBMRegressor(objective=lgb_objective, random_state=42, n_jobs=-1,
                              verbose=-1, **params)
    else:
        raise ValueError(f"unknown model kind: {spec['kind']}")

    if log:
        # Fit on log1p(rides), predict back on the ride scale
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def fit_predict(spec: dict, train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Fit on train_df, return (model, predictions on test_df clipped at 0)."""
    features = spec["features"]
    model = make_model(spec)
    model.fit(train_df[features], train_df[TARGET])
    pred = np.clip(model.predict(test_df[features]), 0, None)  # rides can't be negative
    return model, pred


def seasonal_wape_table(train_df: pd.DataFrame, spec: dict, n_splits: int = 4,
                        test_size: int = 2208) -> dict[int, float]:
    """Expected WAPE for each calendar month, from out-of-sample forecasts.

    Same expanding-window CV as tune.py (D6): the four validation blocks are
    ~3 months each and together cover every calendar month once, always scored
    by a model that never saw them. Uses training rows only, so the test period
    stays untouched. The monitor compares live WAPE with the months in its
    window, so quiet winter months (higher WAPE: fewer rides) are not judged
    against the summer-heavy test-window level. Returns {month: WAPE}; months
    the CV does not cover (less than a year of training data) are missing.
    """
    features = spec["features"]
    X, y = train_df[features], train_df[TARGET]
    parts = []
    for fit_idx, val_idx in TimeSeriesSplit(n_splits=n_splits, test_size=test_size).split(X):
        model = make_model(spec).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        pred = np.clip(model.predict(X.iloc[val_idx]), 0, None)
        parts.append(pd.DataFrame({
            "month": train_df["time"].iloc[val_idx].dt.month.to_numpy(),
            "abs_err": np.abs(y.iloc[val_idx].to_numpy() - pred),
            "rides": y.iloc[val_idx].to_numpy(),
        }))
    oof = pd.concat(parts).groupby("month")
    return {int(m): round(float(v), 4) for m, v in (oof["abs_err"].sum() / oof["rides"].sum()).items()}


# ---- MLflow -------------------------------------------------------------------
def setup_mlflow() -> None:
    """Point MLflow at the tracking store and make sure the experiment exists."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if uri == DEFAULT_TRACKING_URI and mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        # Keep model files in ./mlruns at the repo root, wherever we run from
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_spec(spec: dict) -> None:
    mlflow.log_params({f"{spec['kind']}_{k}": v for k, v in spec["params"].items()})
    mlflow.log_params({
        "model": spec["kind"],
        "objective": spec.get("objective", "squared"),
        "log_target": spec.get("log_target", False),
        "features": ",".join(spec["features"]),
        "n_features": len(spec["features"]),
    })


def train(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    spec: dict | None = None,
    cutoff: str = CUTOFF,
    run_name: str | None = None,
    register: bool = False,
) -> dict:
    """Fit the model, evaluate on the test period, log everything to MLflow.

    train_df, test_df:  output of features.split(). If not given, they are
                        built from data/processed/hourly.csv.
    register:           also register the model and run the champion/challenger
                        check (see promote()).
    Returns {"run_id", "mae", "rmse", "baseline_mae", "baseline_rmse", "promoted"}.
    """
    spec = spec or MODEL_SPEC
    if train_df is None or test_df is None:
        train_df, test_df = split(build_features(load_hourly(), spec["features"]), cutoff)
    features = spec["features"]
    y_test = test_df[TARGET]

    setup_mlflow()

    with mlflow.start_run(run_name=run_name) as run:
        log_spec(spec)
        mlflow.log_params({
            "target": TARGET,
            "split": "chronological",
            "cutoff": cutoff,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_start": str(train_df["time"].min()),
            "train_end": str(train_df["time"].max()),
            "test_start": str(test_df["time"].min()),
            "test_end": str(test_df["time"].max()),
        })

        model, pred = fit_predict(spec, train_df, test_df)

        metrics = {
            "mae": mae(y_test, pred),
            "rmse": rmse(y_test, pred),
            "wape": wape(y_test, pred),
            # Same-hour-last-week baseline from the notebook, for comparison
            "baseline_mae": mae(y_test, test_df["lag_168"]),
            "baseline_rmse": rmse(y_test, test_df["lag_168"]),
        }
        mlflow.log_metrics(metrics)
        seasonal = seasonal_wape_table(train_df, spec)
        mlflow.log_dict({str(m): w for m, w in seasonal.items()}, "seasonal_wape.json")

        X_test = test_df[features].astype("float64")  # float schema: no int/NaN surprises at serving
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            signature=infer_signature(X_test, pred),
            input_example=X_test.head(5),
        )

    result = {"run_id": run.info.run_id, **metrics, "seasonal_wape": seasonal, "promoted": False}
    if register:
        result["promoted"] = promote(info.model_uri, run.info.run_id, metrics, test_df, seasonal)
    return result


# ---- Registry: champion / challenger ----------------------------------------------
def champion_mae(test_df: pd.DataFrame) -> float | None:
    """MAE of the current champion on test_df, or None if there is no champion."""
    client = mlflow.MlflowClient()
    try:
        client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except mlflow.exceptions.MlflowException:
        return None
    champ = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    cols = champ.metadata.get_input_schema().input_names()
    if not set(cols) <= set(test_df.columns):
        return None  # champion needs features this data doesn't have
    pred = np.clip(champ.predict(test_df[cols].astype("float64")), 0, None)
    return mae(test_df[TARGET], pred)


def promote(model_uri: str, run_id: str, metrics: dict, test_df: pd.DataFrame,
            seasonal_wape: dict | None = None) -> bool:
    """Register the challenger; move the champion alias only if it is better on the
    same test window (both models scored on identical rows)."""
    challenger_mae = metrics["mae"]
    current = champion_mae(test_df)
    version = mlflow.register_model(model_uri, MODEL_NAME).version
    client = mlflow.MlflowClient()
    # The monitor compares live error against these (test_wape = expected error level)
    for key in ["mae", "rmse", "wape"]:
        client.set_model_version_tag(MODEL_NAME, version, f"test_{key}", f"{metrics[key]:.4f}")
    client.set_model_version_tag(MODEL_NAME, version, "test_start", str(test_df["time"].min()))
    if seasonal_wape:   # expected WAPE per calendar month (see seasonal_wape_table)
        client.set_model_version_tag(MODEL_NAME, version, "seasonal_wape", json.dumps(seasonal_wape))

    promoted = current is None or challenger_mae < current
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
    decision = "PROMOTED" if promoted else "RETAINED champion"
    champ_txt = "none" if current is None else f"{current:.1f}"
    print(f"Registry: {MODEL_NAME} v{version}  challenger MAE {challenger_mae:.1f} "
          f"vs champion {champ_txt} -> {decision}")
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tags({"registry_version": version, "registry_decision": decision})
    return promoted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true", help="register + champion/challenger")
    parser.add_argument("--baseline", action="store_true", help="train the teammate's FLAML config")
    args = parser.parse_args()

    result = train(spec=BASELINE_SPEC if args.baseline else MODEL_SPEC,
                   register=args.register)
    print("\nDone.")
    print("Run ID:", result["run_id"])
    print(f"Test MAE:  {result['mae']:7.1f}   (same hour last week: {result['baseline_mae']:.1f})")
    print(f"Test RMSE: {result['rmse']:7.1f}   (same hour last week: {result['baseline_rmse']:.1f})")
