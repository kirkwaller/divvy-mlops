import copy
import json
import os
from pathlib import Path

import pytest
import requests


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = os.environ.get(
    "API_BASE_URL", "http://localhost:8000"
)

with open(ROOT / "examples" / "predict_request.json") as f:
    VALID_ROW = json.load(f)["rows"][0]


@pytest.mark.parametrize(
    "feature,value,expected",
    [
        pytest.param(None, None, 200, id="valid-observation"),
        pytest.param("hour", 25, 422, id="invalid-hour"),
        pytest.param("hour", -1, 422, id="negative-hour"),
        pytest.param("hour", 12.5, 422, id="fractional-hour"),
        pytest.param("day_of_week", 7, 422, id="invalid-day"),
        pytest.param("month", 13, 422, id="invalid-month"),
        pytest.param("is_weekend", 2, 422, id="invalid-weekend"),
        pytest.param("is_holiday", 2, 422, id="invalid-holiday"),
        pytest.param("lag_24", -100, 422, id="negative-lag-24"),
        pytest.param("lag_168", -100, 422, id="negative-lag-168"),
        pytest.param("precipitation", -5, 422, id="negative-rain"),
        pytest.param("wind_speed_10m", -10, 422, id="negative-wind"),
        pytest.param("relative_humidity_2m", 120, 422, id="invalid-humidity"),
        pytest.param("hour_sin", 2, 422, id="invalid-cyclical"),
        pytest.param("hour", "invalid", 422, id="incorrect-type"),
        pytest.param("temperature_2m", None, 422, id="null-feature"),
    ],
)
def test_feature_validation(feature, value, expected):
    row = copy.deepcopy(VALID_ROW)

    if feature is not None:
        row[feature] = value

    response = requests.post(
        f"{BASE_URL}/predict",
        json={"rows": [row]},
        timeout=30,
    )

    assert response.status_code == expected, (
        f"Feature: {feature}, Value: {value}, "
        f"Expected: {expected}, Actual: {response.status_code}"
    )


def test_empty_batch():
    response = requests.post(
        f"{BASE_URL}/predict",
        json={"rows": []},
        timeout=30,
    )

    assert response.status_code == 422


def test_oversized_batch():
    response = requests.post(
        f"{BASE_URL}/predict",
        json={"rows": [VALID_ROW] * 10001},
        timeout=30,
    )

    assert response.status_code == 422
