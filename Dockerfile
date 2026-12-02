# Serves the champion model with FastAPI (src/serve.py).
#
# Build (repo root, after training/registering a champion):
#   python src/export_model.py            # copies the champion into model_export/
#   docker build -t divvy-demand-api .
# Run:
#   docker run --rm -p 8000:8000 divvy-demand-api
#   curl localhost:8000/health
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/serve.py src/serve.py
COPY model_export/ model/

ENV MODEL_URI=/app/model \
    PREDICTION_LOG=/app/logs/predictions.csv
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "--app-dir", "src", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
