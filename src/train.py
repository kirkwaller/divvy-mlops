"""
train.py - Train the hourly demand model and log the run to MLflow.

Run from anywhere:   python src/train.py
Needs:               data/processed/hourly.csv   (run src/ingest.py first)
Tracking:            mlflow.db (SQLite) at the repo root, model files in ./mlruns.
                     Set MLFLOW_TRACKING_URI to log somewhere else.
View runs:           cd to the repo root, then run `mlflow ui`
                     (MLflow 3 no longer accepts a plain ./mlruns folder as the
                     tracking store, so run info lives in mlflow.db)

Model: XGBoost with the best config FLAML's AutoML found in
notebooks/split_baseline.ipynb (with weather features). Fixing the config
here makes every run reproducible instead of re-searching each time.
"""
import os

import mlflow
import mlflow.xgboost
import pandas as pd
from mlflow.models import infer_signature
from xgboost import XGBRegressor

from features import (
    CUTOFF, FEATURES, ROOT, TARGET,
    build_features, load_hourly, mae, rmse, split,
)

# ---- Config -----------------------------------------------------------------
EXPERIMENT_NAME = "divvy-demand"
DEFAULT_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
ARTIFACT_DIR = ROOT / "mlruns"

# Best config from FLAML AutoML (notebooks/split_baseline.ipynb, with weather)
XGB_PARAMS = {
    "n_estimators": 8355,
    "max_leaves": 10,
    "min_child_weight": 0.00575016326756851,
    "learning_rate": 0.031919794114496795,
    "subsample": 0.881858057271431,
    "colsample_bylevel": 0.8119424845688562,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0009765625,
    "reg_lambda": 7.331473550077896,
    # How FLAML runs XGBoost when it tunes max_leaves
    "max_depth": 0,
    "grow_policy": "lossguide",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def setup_mlflow() -> None:
    """Point MLflow at the tracking store and make sure the experiment exists."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if uri == DEFAULT_TRACKING_URI and mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        # Keep model files in ./mlruns at the repo root, wherever we run from
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def train(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    params: dict | None = None,
    features: list[str] = FEATURES,
    cutoff: str = CUTOFF,
    run_name: str | None = None,
) -> dict:
    """Fit the model, evaluate on the test period, log everything to MLflow.

    train_df, test_df:  output of features.split(). If not given, they are
                        built from data/processed/hourly.csv.
    Returns {"run_id", "mae", "rmse", "baseline_mae", "baseline_rmse"}.
    """
    params = {**XGB_PARAMS, **(params or {})}
    if train_df is None or test_df is None:
        train_df, test_df = split(build_features(load_hourly()), cutoff)
    X_train, y_train = train_df[features], train_df[TARGET]
    X_test, y_test = test_df[features], test_df[TARGET]

    setup_mlflow()

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({f"xgb_{k}": v for k, v in params.items()})
        mlflow.log_params({
            "model": "xgboost",
            "target": TARGET,
            "features": ",".join(features),
            "n_features": len(features),
            "split": "chronological",
            "cutoff": cutoff,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_start": str(train_df["time"].min()),
            "train_end": str(train_df["time"].max()),
            "test_start": str(test_df["time"].min()),
            "test_end": str(test_df["time"].max()),
        })

        model = XGBRegressor(**params)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        metrics = {
            "mae": mae(y_test, pred),
            "rmse": rmse(y_test, pred),
            # Same-hour-last-week baseline from the notebook, for comparison
            "baseline_mae": mae(y_test, test_df["lag_168"]),
            "baseline_rmse": rmse(y_test, test_df["lag_168"]),
        }
        mlflow.log_metrics(metrics)

        mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(X_test, pred),
            input_example=X_test.head(5),
        )

    return {"run_id": run.info.run_id, **metrics}


if __name__ == "__main__":
    result = train()
    print("\nDone.")
    print("Run ID:", result["run_id"])
    print(f"Test MAE:  {result['mae']:7.1f}   (same hour last week: {result['baseline_mae']:.1f})")
    print(f"Test RMSE: {result['rmse']:7.1f}   (same hour last week: {result['baseline_rmse']:.1f})")
