# divvy-mlops

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/ingest.py     # download Divvy + weather -> data/processed/hourly.csv
python src/train.py      # train XGBoost, log params/metrics/model to MLflow
python src/pipeline.py   # Prefect flow: ingest -> split -> train
mlflow ui                # from the repo root, then open http://127.0.0.1:5000
```

- `src/features.py`: feature engineering, chronological split (cutoff 2026-08-01) and MAE/RMSE, taken from `notebooks/split_baseline.ipynb`.
- MLflow logs to `mlflow.db` (SQLite) with model files in `mlruns/`, both at the repo root and gitignored. Set `MLFLOW_TRACKING_URI` to use a different tracking server.
