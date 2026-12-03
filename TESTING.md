# Divvy Demand API — Testing and Performance Evaluation

## 1. Objective

The objective of this component is to evaluate and improve the
reliability, robustness, and operational performance of the
deployed Divvy hourly demand forecasting model.

The evaluation focuses on three areas:

- API input validation and error handling
- Prediction integrity and functional correctness
- Inference latency, throughput, and scalability

All experiments were conducted against the containerized FastAPI
service serving the exported MLflow champion model.

## 2. Deployment Architecture

The trained model is registered in MLflow under `divvy-demand`
and assigned the `champion` alias. The champion model is exported
and packaged into a Docker image containing the FastAPI service
and its inference dependencies.

The API exposes three endpoints:

| Endpoint | Purpose |
|---|---|
| GET /health | Verify service availability |
| GET /model-info | Retrieve model metadata and expected features |
| POST /predict | Generate hourly demand predictions |

The container includes an automated health check and supports
both individual and batch prediction requests.

## 3. Baseline Input Validation

The original API dynamically generated its input schema from
the MLflow model signature. Although this ensured that required
features were present and convertible to numeric values, it
did not enforce domain-specific constraints.

Consequently, the API accepted logically invalid observations,
including:

- Hours outside the range 0–23
- Fractional calendar values
- Invalid day-of-week and month values
- Nonbinary weekend and holiday indicators
- Negative historical demand values
- Negative precipitation and wind speed
- Relative humidity above 100%
- Cyclical features outside the range [-1, 1]

These observations could reach the model and produce predictions
despite representing invalid inputs.

### Baseline Results

| Metric | Result |
|---|---:|
| Total validation tests | 18 |
| Passed | 5 |
| Failed | 13 |
| Pass rate | 27.8% |

## 4. Input Validation Improvements

Domain-specific validation constraints were introduced in
`src/serve.py` using Pydantic field constraints and validators.

| Feature | Validation rule |
|---|---|
| hour | Integer between 0 and 23 |
| day_of_week | Integer between 0 and 6 |
| month | Integer between 1 and 12 |
| is_weekend | Binary integer |
| is_holiday | Binary integer |
| lag_24 | Nonnegative |
| lag_168 | Nonnegative |
| precipitation | Nonnegative |
| wind_speed_10m | Nonnegative |
| relative_humidity_2m | Between 0 and 100 |
| Cyclical features | Between -1 and 1 |
| All numeric features | Finite and non-null |

The original MLflow-derived dynamic schema was preserved.
Invalid observations are rejected with HTTP status code 422
before reaching the prediction model.

The existing batch size constraints of 1 to 10,000 observations
were also verified.

### Before and After Results

| Metric | Baseline | Improved |
|---|---:|---:|
| Total tests | 18 | 18 |
| Passed | 5 | 18 |
| Failed | 13 | 0 |
| Pass rate | 27.8% | 100.0% |

The improvements increased the validation test pass rate by
72.2 percentage points and resolved all 13 observed failures.

## 5. Automated Prediction Integrity Testing

Nine additional automated tests were implemented to evaluate
the behavior of the deployed prediction service.

These tests verify:

1. Successful individual predictions
2. Correct batch prediction counts
3. Nonnegative predictions
4. Finite predictions
5. Deterministic predictions for repeated inputs
6. Consistency between individual and batch inference
7. Preservation of prediction ordering
8. Correct response schema
9. Model identification in API responses

All nine prediction integrity tests passed.

Combined with the 18 input validation tests, the complete
functional test suite achieved a 100% pass rate across
27 automated tests.

These tests evaluate serving behavior and prediction integrity,
rather than statistical forecasting accuracy.

## 6. Performance Benchmarking

Three performance experiments were conducted against the
local Dockerized API following a warm-up period.

### Experiment 1: Response Latency

The API processed 100 sequential single-observation requests.

| Metric | Result |
|---|---:|
| Successful requests | 100/100 |
| Mean latency | 4.86 ms |
| Median latency | 4.88 ms |
| P95 latency | 6.02 ms |
| P99 latency | 6.79 ms |
| Maximum latency | 7.53 ms |
| Throughput | 203.42 requests/sec |

The API demonstrated low and consistent response latency
under sequential request conditions.

### Experiment 2: Batch Scalability

Five batch sizes were evaluated using 10 requests per batch size.

| Batch size | Mean latency (ms) | Predictions/sec | Success rate |
|---:|---:|---:|---:|
| 1 | 4.55 | 218 | 100% |
| 10 | 5.40 | 1,841 | 100% |
| 100 | 11.21 | 8,822 | 100% |
| 1,000 | 24.33 | 40,747 | 100% |
| 10,000 | 202.39 | 48,890 | 100% |

Batch inference substantially increased prediction throughput
by amortizing per-request processing overhead across multiple
observations.

The maximum tested batch size achieved approximately 224 times
the prediction throughput of single-observation requests.

However, increasing batch size from 1,000 to 10,000 produced
only a 20% throughput improvement while increasing mean
response latency by approximately 8.3 times.

A batch size of approximately 1,000 observations therefore
represents a favorable throughput-latency trade-off among
the tested configurations.

### Experiment 3: Concurrent Load

Five concurrency levels were evaluated using 200 requests
per configuration.

| Workers | Mean latency (ms) | P95 latency (ms) | Requests/sec |
|---:|---:|---:|---:|
| 1 | 5.70 | 7.50 | 172.52 |
| 5 | 13.28 | 17.41 | 361.82 |
| 10 | 24.40 | 30.99 | 395.86 |
| 20 | 44.08 | 68.69 | 430.61 |
| 50 | 107.80 | 148.93 | 415.66 |

All requests completed successfully at every tested
concurrency level.

The highest observed throughput occurred at 20 concurrent
client workers, reaching approximately 431 requests per second.

Increasing concurrency from 20 to 50 workers reduced throughput
by approximately 3.5% while increasing mean response latency
by approximately 145%.

This suggests an apparent saturation point in the tested
deployment, potentially associated with resource contention
and request queuing. Further profiling would be required to
identify the precise bottleneck.

## 7. Summary of Results

| Metric | Result |
|---|---:|
| Baseline validation pass rate | 27.8% |
| Improved validation pass rate | 100% |
| Validation improvement | +72.2 percentage points |
| Functional tests passed | 27/27 |
| Benchmark requests successful | 1,150/1,150 |
| Sequential mean latency | 4.86 ms |
| Sequential P95 latency | 6.02 ms |
| Peak batch throughput | 48,890 predictions/sec |
| Peak concurrent throughput | 430.61 requests/sec |

![API Testing and Performance](reports/api_performance.png)

## 8. Operational Recommendations

- Use individual prediction requests for latency-sensitive
  applications.
- Use batch inference for bulk forecasting workloads.
- Consider batches of approximately 1,000 observations when
  balancing throughput and response latency.
- Monitor tail latency and request throughput as concurrent
  traffic increases.
- Run automated functional tests whenever the model or serving
  infrastructure changes.
- Repeat performance benchmarks after infrastructure changes
  or model promotion.

## 9. Reproducibility

Run the following commands from the repository root using
the configured project Python environment.

### Train and register the model

    python src/train.py --register

### Export the champion model

    python src/export_model.py

### Build the Docker image

    docker build -t divvy-demand-api .

### Start the API

    docker run --rm -d \
        --name divvy-demand-api \
        -p 8000:8000 \
        divvy-demand-api

### Verify service availability

    curl http://localhost:8000/health

### Install testing and visualization dependencies

    python -m pip install pytest matplotlib

### Run automated functional tests

    python -m pytest tests/ -v \
        --junitxml=reports/api_test_suite.xml

### Generate the improved validation report

    python -m pytest tests/test_api_validation.py -v \
        --junitxml=reports/api_validation_improved.xml

### Generate the prediction integrity report

    python -m pytest tests/test_prediction_integrity.py -v \
        --junitxml=reports/prediction_integrity.xml

### Run performance benchmarks

    python tests/benchmark_api.py

### Generate performance visualizations

    python tests/visualize_results.py

The visualization script reads the saved XML and CSV reports
and exports a consolidated PNG and PDF figure.

The baseline validation report is a historical artifact
generated against the original implementation before the
validation improvements were introduced. Running the tests
against the improved implementation will not reproduce the
original failures.

## 10. Limitations and Future Work

The benchmarks were conducted on a local Docker deployment
using short, synthetic workloads. The measured results should
not be interpreted as guaranteed production capacity.

The experiments did not evaluate sustained traffic, distributed
deployment, CPU and memory utilization, or network latency
across remote clients.

The observed 100% success rate applies only to the requests
and test cases evaluated.

Input validation enforces individual feature constraints but
does not establish consistency between related features, such
as an hour and its cyclical encoding.

The serving environment also produced warnings concerning
differences between training and inference dependencies.
Although the tested deployment operated successfully,
aligning these environments would improve reproducibility.

Future work could include:

- Sustained load and stress testing
- CPU and memory profiling
- Multiple server worker configurations
- Persistent and concurrency-safe prediction logging
- Cross-feature consistency validation
- Continuous integration of automated API tests
- Production latency and availability monitoring

## 11. Contribution Summary

This component extends the existing MLOps pipeline by
introducing domain-specific API input validation, automated
functional testing, reproducible performance benchmarking,
and automated visualization of deployment evaluation results.

The resulting service demonstrates improved input robustness,
consistent prediction behavior across the tested cases, and
efficient inference under the evaluated local workloads.
