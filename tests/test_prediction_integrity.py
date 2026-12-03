import copy
import json
import math
from pathlib import Path

import pytest
import requests

URL = "http://localhost:8000/predict"

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "examples" / "predict_request.json") as f:
    VALID_ROWS = json.load(f)["rows"]


def predict(rows):
    response = requests.post(
        URL,
        json={"rows": rows},
        timeout=30,
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_single_prediction():
    result = predict([VALID_ROWS[0]])
    assert len(result["predictions"]) == 1


def test_batch_prediction_count():
    result = predict(VALID_ROWS)
    assert len(result["predictions"]) == len(VALID_ROWS)


def test_nonnegative_predictions():
    result = predict(VALID_ROWS)
    assert all(p >= 0 for p in result["predictions"])


def test_finite_predictions():
    result = predict(VALID_ROWS)
    assert all(math.isfinite(p) for p in result["predictions"])


def test_deterministic_predictions():
    first = predict(VALID_ROWS)["predictions"]
    second = predict(VALID_ROWS)["predictions"]
    assert first == second


def test_batch_consistency():
    batch = predict(VALID_ROWS)["predictions"]

    individual = [
        predict([row])["predictions"][0]
        for row in VALID_ROWS
    ]

    assert batch == pytest.approx(individual, abs=0.1)


def test_prediction_ordering():
    original = predict(VALID_ROWS)["predictions"]

    reversed_rows = list(reversed(VALID_ROWS))
    reversed_predictions = predict(reversed_rows)["predictions"]

    assert reversed_predictions == pytest.approx(
        list(reversed(original)), abs=0.1
    )


def test_response_schema():
    result = predict(VALID_ROWS)

    assert "predictions" in result
    assert "model_uri" in result
    assert isinstance(result["predictions"], list)
    assert all(
        isinstance(p, (int, float))
        for p in result["predictions"]
    )


def test_model_identification():
    result = predict(VALID_ROWS)

    response = requests.get(
        "http://localhost:8000/model-info",
        timeout=30,
    )

    assert response.status_code == 200
    assert result["model_uri"] == response.json()["model_uri"]
    assert result["model_uri"]
