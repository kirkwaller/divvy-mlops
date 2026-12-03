"""
serve.py - FastAPI app that serves the champion model.

Run locally (repo root):   uvicorn --app-dir src serve:app --port 8000
Run in Docker:             see Dockerfile / README
Endpoints:
  GET  /health       model loaded? which model?
  GET  /model-info   model URI, registry version, expected feature columns
  POST /predict      {"rows": [{feature: value, ...}, ...]} -> {"predictions": [...]}

Which model:  MODEL_URI env var. Default "models:/divvy-demand@champion" (the
registry alias, so promoting a new champion needs only a restart, no code
change). In Docker it points at a model folder copied into the image
(src/export_model.py), so the container does not need the tracking database.

The request schema (FeatureRow) is generated from the model's MLflow signature,
so it always matches the features the model was trained on. Clients build the
features with src/features.py (calendar, lags >= 24h, weather forecast).

Every prediction is appended to logs/predictions.csv (PREDICTION_LOG env var),
which src/monitor.py can use as "current" data once actuals arrive.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model, field_validator

# ---- Config -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_URI = os.environ.get("MODEL_URI", "models:/divvy-demand@champion")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
PREDICTION_LOG = Path(os.environ.get("PREDICTION_LOG", ROOT / "logs" / "predictions.csv"))
MAX_ROWS = 10_000


def load_model(uri: str = MODEL_URI):
    """Load the pyfunc model and the ordered list of input columns."""
    if uri.startswith("models:/") or uri.startswith("runs:/"):
        mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.pyfunc.load_model(uri)
    columns = model.metadata.get_input_schema().input_names()
    return model, columns


def create_app(uri: str = MODEL_URI) -> FastAPI:
    model, columns = load_model(uri)

    # Domain-specific constraints for model input features.
    feature_constraints = {
        "hour": {"ge": 0, "le": 23},
        "day_of_week": {"ge": 0, "le": 6},
        "month": {"ge": 1, "le": 12},
        "is_weekend": {"ge": 0, "le": 1},
        "is_holiday": {"ge": 0, "le": 1},
        "lag_24": {"ge": 0},
        "lag_168": {"ge": 0},
        "precipitation": {"ge": 0},
        "wind_speed_10m": {"ge": 0},
        "relative_humidity_2m": {"ge": 0, "le": 100},
        "hour_sin": {"ge": -1, "le": 1},
        "hour_cos": {"ge": -1, "le": 1},
        "dow_sin": {"ge": -1, "le": 1},
        "dow_cos": {"ge": -1, "le": 1},
        "month_sin": {"ge": -1, "le": 1},
        "month_cos": {"ge": -1, "le": 1},
    }

    integer_features = {
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "is_holiday",
    }

    def validate_integer(cls, value):
        if not value.is_integer():
            raise ValueError("Value must be a whole number")
        return value

    validators = {}

    for feature in columns:
        if feature in integer_features:
            validators[f"validate_{feature}"] = (
                field_validator(feature)(validate_integer)
            )

    # Preserve the dynamic MLflow-derived feature schema.
    FeatureRow = create_model(
        "FeatureRow",
        __validators__=validators,
        **{
            c: (
                float,
                Field(
                    ...,
                    allow_inf_nan=False,
                    **feature_constraints.get(c, {}),
                ),
            )
            for c in columns
        },
    )

    class PredictRequest(BaseModel):
        rows: list[FeatureRow] = Field(..., min_length=1, max_length=MAX_ROWS)

    class PredictResponse(BaseModel):
        predictions: list[float]
        model_uri: str

    app = FastAPI(title="Divvy hourly demand", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_uri": uri}

    @app.get("/model-info")
    def model_info():
        return {
            "model_uri": uri,
            "run_id": model.metadata.run_id,
            "features": columns,
            "flavors": list(model.metadata.flavors),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        X = pd.DataFrame([r.model_dump() for r in req.rows])[columns].astype("float64")
        try:
            pred = np.clip(np.asarray(model.predict(X), dtype=float), 0, None)
        except Exception as e:  # schema/value problems come back as 422, not 500
            raise HTTPException(status_code=422, detail=str(e))
        log_predictions(X, pred)
        return {"predictions": pred.round(1).tolist(), "model_uri": uri}

    return app


def log_predictions(X: pd.DataFrame, pred: np.ndarray) -> None:
    """Append inputs + predictions for monitoring. Logging never breaks serving."""
    try:
        PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        out = X.assign(prediction=pred, logged_at=datetime.now(timezone.utc).isoformat())
        out.to_csv(PREDICTION_LOG, mode="a", header=not PREDICTION_LOG.exists(), index=False)
    except OSError:
        pass


app = create_app()
