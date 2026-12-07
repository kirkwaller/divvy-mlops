# divvy-mlops

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/ingest.py              # download Divvy + weather -> data/processed/hourly.csv
python src/tune.py                # time-series CV search (~25 min); --quick for a smoke test
python src/train.py --register    # train the tuned model, log to MLflow, champion/challenger
python src/validate.py            # data validation gate (the pipeline runs it before training)
python src/pipeline.py            # Prefect: ingest -> validate -> split -> train/register -> monitor
python src/pipeline.py monitor    # Prefect: monitor the champion, retrain if the rule fires
python src/pipeline.py serve      # Prefect: schedules (monthly retrain, weekly monitor)
python src/monitor.py             # Evidently drift + performance report for the champion
python src/scenarios.py           # "change in test dataset" scenarios -> reports/scenarios.csv
mlflow ui                         # from the repo root, then open http://127.0.0.1:5000
```

## Serve the model

Locally, straight from the registry (`models:/divvy-demand@champion`):

```bash
uvicorn --app-dir src serve:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request.json
# {"predictions":[1008.7,1082.5,2033.1],"model_uri":"models:/divvy-demand@champion"}
```

In Docker (the champion is copied into the image, no tracking DB needed):

```bash
python src/export_model.py
docker build -t divvy-demand-api .
docker run --rm -p 8000:8000 divvy-demand-api
```

Interactive API docs: http://localhost:8000/docs

## Layout

| File | What it does |
|---|---|
| `src/ingest.py` | Divvy trips + Open-Meteo weather -> hourly table |
| `src/features.py` | features, chronological split (cutoff 2026-08-01), MAE/RMSE/WAPE |
| `src/tune.py` | feature selection, objective, Optuna search; CV on the training period only |
| `src/train.py` | trains `MODEL_SPEC`, logs to MLflow, registers + champion/challenger |
| `src/serve.py` | FastAPI app (`/health`, `/model-info`, `/predict`) |
| `src/export_model.py` | copies the champion into `model_export/` for Docker |
| `src/validate.py` | data validation gate that must pass before retraining |
| `src/monitor.py` | Evidently drift + performance monitoring, retrain rule (seasonal expected WAPE) |
| `src/scenarios.py` | changed test datasets: stale model, winter, sensor faults, demand shock |
| `src/pipeline.py` | Prefect flows and schedules |
| `reports/` | tuning results, best spec, scenario table (HTML reports are gitignored) |
| `DECISIONS.md` | every design decision, alternatives and evidence |

MLflow logs to `mlflow.db` (SQLite) with model files in `mlruns/`, both at the repo root and gitignored. Set `MLFLOW_TRACKING_URI` to use a different tracking server.
