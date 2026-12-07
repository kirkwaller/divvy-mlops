# Design decisions

This file explains every decision in the MLflow / Prefect / tuning / deployment / monitoring work, the alternatives we considered, and the evidence behind each choice. Numbers come from `reports/tuning_results.csv`, `reports/scenarios.csv` and the MLflow experiments, which you can see with `mlflow ui`.

**Summary of results**

| | CV MAE (train period) | Test MAE | Test RMSE |
|---|---|---|---|
| Same hour last week (naive) | - | 298.6 | 511.5 |
| Teammate's FLAML XGBoost (before) | 120.6 | 199.0 | 311.1 |
| **Tuned XGBoost (after, champion)** | **111.9** | **181.8** | **286.7** |

That is 8.6% lower test MAE and 7.8% lower test RMSE. The test period (Aug–Oct 2026) was scored once, after the winner had been chosen.

---

## Phase 1: MLflow training script and Prefect pipeline

### D1. Move the split, features and metrics into `src/features.py`
- **Decision:** Copy the notebook's logic as-is into an importable module: chronological split at 2026-08-01, calendar features + `lag_24` + `lag_168` + weather, and the `mae()` / `rmse()` functions.
- **Why:** The logic only existed in `notebooks/split_baseline.ipynb`. Scripts and Prefect tasks can't import a notebook, and copying the code into each script would let the copies drift apart.
- **Alternatives:** Run the notebook with papermill (heavy, and can't be imported). Duplicate the code in `train.py` (it would drift).
- **Evidence:** `train.py` reproduces the notebook's FLAML result: test MAE 198.98 / RMSE 311.06, against 198.9 / 311.0 in the notebook.

### D2. Use the fixed FLAML config instead of re-running AutoML
- **Decision:** In phase 1, hard-code the best config FLAML found (XGBoost, 8355 trees, max_leaves 10, …).
- **Why:** The results are reproducible and a training run takes ~20 s instead of 2 min. It also drops a dependency: FLAML needs `xgboost<3`, which conflicts with the current xgboost 3.2.
- **Alternatives:** Re-run FLAML each time. That's slower, the result can change between runs, and the pipeline would end up training a different model each time.

### D3. MLflow tracking store: SQLite `mlflow.db`, with artifacts in `./mlruns`
- **Decision:** `sqlite:///<repo>/mlflow.db` is the default tracking URI. Models and other artifacts go in `./mlruns`. `MLFLOW_TRACKING_URI` overrides both.
- **Why:** MLflow 3.18 refuses a plain `./mlruns` file store; it raises an error saying the file store is in maintenance mode. SQLite is what MLflow recommends instead, and it is also what plain `mlflow ui` reads from the repo root. The Model Registry (D13) needs a database-backed store anyway.
- **Alternatives:** Set `MLFLOW_ALLOW_FILE_STORE=true` (a deprecated store with no registry), or run a tracking server (more setup than a course project needs).

### D4. Prefect for orchestration, with tasks that call existing functions
- **Decision:** Each `@task` wraps an existing function (`ingest.main`, `features.split`, `train.train`, `monitor.main`). `cache_policy=NONE` because DataFrames are passed between tasks. Ingest retries twice, since it is the only step that touches the network.
- **Why:** Every script still runs on its own, and Prefect adds retries, logging, scheduling and a UI.

---

## Phase 2: Optimizing error

### D5. Forecast horizon: day-ahead, so no lag shorter than 24 h
- **Decision:** Every demand feature looks at least 24 hours back.
- **Why:** The teammate's features (`lag_24`, `lag_168`) already imply a day-ahead forecast: predict tomorrow's 24 hours using everything up to today. That is also the useful horizon for rebalancing bikes and planning staff. `lag_1`–`lag_3` would cut MAE a lot, but they change the problem to next-hour nowcasting, and a nowcast can't be used to plan the next day. So we did not try them.
- **Assumption:** Weather features use the observed weather for that hour. In real use, that would be a next-day weather forecast, and forecast error would make real-world MAE somewhat worse than reported here. All models share this assumption, so the comparisons are fair.

### D6. Validation: time-series CV on the training period only
- **Decision:** `TimeSeriesSplit(n_splits=4, test_size=2208)` on train rows only (before 2026-08-01). Each fold validates on the ~3 months after its training data, the same length as the test set:

  | Fold | Train | Validate |
  |---|---|---|
  | 0 | 2024-11-29 → 2025-07-28 | 2025-07-29 → 2025-10-28 |
  | 1 | 2024-11-29 → 2025-10-28 | 2025-10-29 → 2026-01-28 |
  | 2 | 2024-11-29 → 2026-01-28 | 2026-01-29 → 2026-04-30 |
  | 3 | 2024-11-29 → 2026-04-30 | 2026-05-01 → 2026-07-31 |

- **Why:** Choosing models on the test set would make the reported test score optimistic. The folds expand forward in time, so no future data is used for training, and together they cover every season, so a model can't win by doing well in summer only.
- **Selection metric:** mean CV MAE (MAE is the project's primary metric). RMSE is reported alongside.
- **Alternatives:** A single holdout window (noisier, and only one season), or shuffled K-fold (leaks future information).

### D7. All candidates are compared on the same rows
- **Decision:** Tuning uses `build_features(df, ALL_FEATURES)`, which drops the first 672 hours, the longest lookback of any candidate feature. Every feature set is therefore scored on exactly the same 14,640 training rows.
- **Why:** Otherwise a feature set with shorter lags would be trained and scored on more rows, and the comparison would mix two effects.
- **Side effect:** The reference model's CV MAE (120.6) is computed on these rows. The final trained models use the rows their own features allow.

### D8. Features: greedy forward selection, keep a group only if CV MAE improves by more than 0.25%

| Group added (cumulative) | Columns | CV MAE | Decision |
|---|---|---|---|
| reference (teammate's 10 features) | calendar + lag_24 + lag_168 + 4 weather | 120.6 | - |
| + holiday | `is_holiday` (US federal calendar) | 116.9 (−3.1%) | **kept**: holidays behave like weekends |
| + rolling | previous-day mean, previous-week mean, same hour over the last 4 weeks | 126.7 (+8.4%) | **dropped**: smoothed levels lag behind fast seasonal ramps and add noise |
| + cyclical | sin/cos of hour, day of week, month | 114.9 (−1.7%) | **kept**: lets the model treat 23:00 as next to 00:00 and December as next to January |
| + interaction | `hour_x_weekend` | 114.8 (−0.07%) | **dropped**: below the 0.25% bar; trees already find this split |

- **Final features (17):** the teammate's 10 + `is_holiday` + 6 cyclical encodings.
- **Why the 0.25% bar:** Features that barely help add maintenance and drift surface for no real gain.

### D9. Objective: absolute error on a log1p target

| Objective | CV MAE | CV RMSE |
|---|---|---|
| squared (teammate's objective, on the D8 features) | 114.9 | 191.5 |
| squared + log1p | 119.2 | 199.4 |
| absolute | 114.4 | 190.8 |
| **absolute + log1p** | **112.3** | **187.1** |
| pseudo-Huber | 114.7 | 189.5 |
| pseudo-Huber + log1p | diverged (inf) | - |

- **Why absolute error:** Training on the metric we report (MAE) targets the median, which suits a right-skewed count target. **Why log1p:** The error grows with ride volume (busy summer afternoons versus nights), and the log scale keeps the busiest hours from dominating training. Predictions are converted back with `expm1` and clipped at 0.
- **Pseudo-Huber + log1p:** With slope 0.5 it diverged (inf predictions after `expm1`). It is recorded rather than hidden, and was not tuned further because absolute error already won.

### D10. Search: Optuna (TPE + median pruning) over XGBoost and LightGBM
- **Budget:** up to 60 trials or 8 minutes per model family. In practice this was 21 XGBoost trials and 31 LightGBM trials, and pruned trials stopped after 1–2 folds.
- **Search space:** trees 300–4000, learning rate 0.01–0.2, leaves 8–128, min child weight/samples, subsample, column subsample, L1/L2 regularization. The objective is chosen from the two best pairs found in D9.
- **Results:** best XGBoost CV MAE **111.9** (RMSE 186.8); best LightGBM 113.2 (RMSE 190.3).
- **Winner:** XGBoost trial 12 (3440 trees, learning rate 0.039, 15 leaves, absolute error + log1p). It is stored as `MODEL_SPEC` in `train.py` and in `reports/best_spec.json`.
- **Why XGBoost over LightGBM:** lower CV MAE and RMSE. It was also the teammate's AutoML pick, so the model family stays the same.
- **Alternatives:** Re-running FLAML (no control over the CV scheme or features), or grid search (wasteful on a 9-dimensional space).

### D11. Promotion rule: change `train.py` defaults only if the winner beats the old model on CV
- The winner's CV MAE was 111.9 against the reference's 120.6 (−7.2%), and it beat the reference on every fold (138/61/78/171 vs 155/70/83/175). So `MODEL_SPEC` was updated. `BASELINE_SPEC` is kept, and `python src/train.py --baseline` still trains the teammate's model.
- On the test set, scored once: MAE **199.0 → 181.8**, RMSE **311.1 → 286.7**.

### D12. MLflow serialization: skops with an explicit trusted-type list
- MLflow 3.18 saves sklearn models with skops by default and refused the XGBoost classes. Instead of switching back to pickle, `train.py` passes `skops_trusted_types` with just the six types the model contains (the XGBoost and LightGBM classes, plus `numpy.log1p` and `numpy.expm1`). Loading a skops file can't run arbitrary code the way unpickling can.

---

## Phase 3: Registry and deployment

### D13. Model Registry: model `divvy-demand`, alias `champion`, champion/challenger promotion
- **Decision:** `train.py --register` (and the Prefect pipeline) registers every new model. The `champion` alias moves to it only if its MAE on the same test window is lower than the current champion's, with both models scored on the same rows. Each version is tagged with `test_mae`, `test_rmse` and `test_wape`.
- **Evidence:** v1 (the teammate's config, MAE 199.0) was promoted when the registry was empty. v2 (tuned, 181.8) then beat it and was promoted, and the log shows `challenger MAE 181.8 vs champion 199.0 -> PROMOTED`.
- **Why an alias, not a stage:** Stages are deprecated in MLflow 3. Serving loads `models:/divvy-demand@champion`, so promoting a model needs a restart but no code change. This follows the champion/challenger pattern from workshop 3, notebook 3.

### D14. Serving: a FastAPI app with a schema generated from the model signature
- **Endpoints:** `/health`, `/model-info` and `/predict`. The body is `{"rows": [{feature: value}, …]}` with up to 10,000 rows, and each row is a pydantic `FeatureRow` with one required float per model feature.
- **Why generate the schema from the signature:** The request schema always matches what the model was trained on. If features change after a retrain, the API updates itself and can't silently accept the wrong columns. Missing fields return 422, which was tested.
- **Feature computation stays with the client** (via `features.build_features`). The lags need ride history the API doesn't hold. A `/forecast?date=` endpoint that reads history from a store would be the next step.
- **Prediction logging:** Inputs and predictions are appended to `logs/predictions.csv`, which becomes monitoring data once actual ride counts arrive.
- **Alternatives:** `mlflow models serve` (no custom validation, logging or docs page) or BentoML/Seldon (too much infrastructure for this project).
- **Evidence:** `curl /predict` on real rows from 2026-10-01 08:00, 2026-10-01 17:00 and 2026-10-04 14:00 returned `[1008.7, 1082.5, 2033.1]`; the actuals were 1494, 1086 and 2072.

### D15. Docker: the champion is copied into the image
- `src/export_model.py` downloads `models:/divvy-demand@champion` into `model_export/`. The image copies that folder and sets `MODEL_URI=/app/model`, so the container doesn't need `mlflow.db` or `./mlruns`.
- `requirements-serve.txt` pins the training environment's exact versions so the saved model loads identically. It uses `mlflow-skinny` rather than full MLflow.
- **Evidence:** We built the image (`divvy-demand-api`, 2.1 GB, mostly xgboost and lightgbm wheels). It started cleanly and returned the same predictions as the local server.

### D16. Schedule: retrain monthly, monitor weekly (Prefect `serve`)
- `python src/pipeline.py serve` runs two deployments: `divvy-monthly-retrain` (cron `0 6 8 * *`) and `divvy-weekly-monitor` (cron `0 7 * * 1`). Both registered successfully.
- **Why the 8th of the month:** Divvy publishes the previous month's trips in the first week of each month.
- **Why monthly:** The S1 scenario shows that six months without retraining costs about 7% MAE, and monthly retraining recovers it.
- **Why a weekly monitor:** It catches sudden breaks between monthly retrains. The monitoring flow starts the training flow if the retrain rule fires.
- **Limitation:** The dataset is static (it ends October 2026), so the cutoff is fixed at 2026-08-01. In production, the cutoff would be "three months before the newest data".

---

## Phase 4: Monitoring

### D17. Evidently 0.7, following `../cancer_drift_monitoring`
- The report has three parts: `DataDriftPreset` on the monitored features, `ValueDrift` on the prediction, and `RegressionPreset`. HTML reports go to `reports/monitoring/` (gitignored at about 4 MB each, and also logged to MLflow). Summary metrics are logged to the `divvy-demand-monitoring` experiment.
- **pandas pin:** Evidently 0.7 imports a pandas internal that pandas 3 removed, so `requirements.txt` pins `pandas>=2.2,<2.3`, as the class notebook did. All other scripts were re-run on pandas 2.2.3, and the numbers are unchanged.

### D18. Reference window: the same calendar window 52 weeks earlier
- **Decision:** The current window is compared with the same dates one year earlier (364 days, so weekdays line up). If there isn't a year of history, the reference falls back to the three months before the window.
- **Why:** Ridership and weather are strongly seasonal. Comparing August–October with the training data, or with the months right before, would flag summer-to-fall as drift every year.

### D19. Monitored columns: weather + demand lags + prediction; calendar features excluded
- Calendar features (`hour`, `month`, cyclical encodings, holiday) are deterministic and differ between any two windows by construction, so they would always look like drift.
- **Drift test:** Evidently's default for samples over 1000 rows: normed Wasserstein distance, with a column flagged as drifted at ≥ 0.1. This was checked in the report's metric names.

### D20. Retrain rule (`monitor.retrain_decision`)
Retrain if **any** of these is true:
1. **Error degradation:** current WAPE > 1.25 × the model's *seasonal* expected WAPE for the months in the window (D24; before D24 this was the single WAPE at promotion). We use WAPE (MAE divided by mean rides) because raw MAE isn't comparable between a busy summer and a quiet winter.
2. **Worse than naive:** the model's MAE ≥ the MAE of the same-hour-last-week forecast.
3. **Broad drift that reaches the output:** drift share ≥ 0.5 **and** Evidently flags drift in the prediction.

Input drift on its own only sets `drift_alert` for a human to look at.

- **Why the rule changed during development:** The first version also retrained on drift share ≥ 0.5 alone. On the real test window it fired, with 5 of 6 columns drifting against fall 2025: fall 2026 was wetter (precipitation 0.06 → 0.22 mm/h), more humid (72 → 78%), and ridership was about 12% higher. Yet the model was at its expected error (WAPE 0.167) and 39% better than naive. Retraining on input drift alone would produce constant false alarms. Actual ride counts arrive within the hour, so we can measure error directly, and error is the primary signal.
- **Why 1.25:** It is a judgment call, the same kind as workshop 3's AUC floor, and the scenarios tested it. It catches broken inputs (S3/S4 at 2.1× and 4.1× the seasonal expectation). The margin on healthy data is thin: the real test window is at 1.22× (0.166 vs 0.137 expected), so the real window sits just under the line. See D24.

---

## Phase 5: Changes in the test dataset (`src/scenarios.py`)

### D21. What we changed and why
This follows the course's "change the test set" exercise (`../cancer_drift_monitoring`, where scenarios A, A+B and A+B+C alter test inputs), adapted to a time series. We also added natural changes that only a time series has: a stale model, a different season, and a real demand shift. In each scenario the model is the tuned `MODEL_SPEC`, trained only on data before its cutoff, and the monitor and retrain rule are the same as in production.

- **"Remedy" column:** the error after retraining at the start of every month of the window (a rolling cutoff). For S3/S4 the correct fix is the data pipeline, not retraining, so the error with corrected data (= S0) is shown instead.
- **Rolling the cutoff to newer months:** the data ends October 2026, and November isn't published yet. So the rolling cutoff is shown inside the test window (retrain on Aug 1, Sep 1 and Oct 1, each time scoring the next month), and S1 rolls the training cutoff backward.

| | Scenario | MAE | RMSE | WAPE (seasonal expected) | Drifted columns | Prediction drift | Rule fires? | Data validation | Action | MAE after remedy |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 | Real test window, Aug–Oct 2026 | 181.4 | 285.4 | 0.166 (0.137) | 5/6 (alert only) | no | **no** | pass | none | 178.5 (monthly retrain) |
| S1 | Stale model trained to 2026-02-01 | 194.6 | 309.0 | 0.179 (0.137) | 5/6 (alert only) | no | **yes** (WAPE) | pass | **retrain** | 178.5 (monthly retrain) |
| S2 | Winter window, Dec 2025–Feb 2026 | 44.9 | 76.1 | 0.202 (0.201) | 3/6 | no | **no** | pass | none | 44.3 (monthly retrain) |
| S3 | Temperature sensor reads 10 °C low | 314.6 | 447.6 | 0.289 (0.137) | 5/6 | yes | **yes** (all 3 rules) | **fail** (−1.54 SD) | **blocked** | 181.4 (fix data) |
| S4 | S3 + rain stuck at +2 mm/h | 606.9 | 788.5 | 0.557 (0.137) | 5/6 | yes | **yes** (all 3 rules) | **fail** (0% dry hours; temperature) | **blocked** | 181.4 (fix data) |
| S5 | Real demand down 30% from 2026-08-01 | 128.3 | 200.3 | 0.168 (0.137) | 5/6 | yes | **yes** (drift + prediction drift) | pass | **retrain** | 124.1 (monthly retrain) |

"Rule fires" is the retrain rule of D20. "Action" combines it with the validation gate of D23: a rule that fires on invalid data is blocked, not acted on.

Full table: `reports/scenarios.csv`. The Evidently HTML for each scenario is in `reports/monitoring/scenario_S*.html` and in the MLflow experiment `divvy-demand-monitoring`.

### D22. What the scenarios show, and how they shaped the design
- **S0, the real window:** The rule correctly does not fire, even though a naive drift trigger would have, because input drift is high but the error is within tolerance (1.22× the seasonal expectation; tolerance is 1.25×). Monthly retraining would still cut MAE from 181.4 to 178.5 (−1.6%). That is the evidence for the monthly schedule (D16).
- **S1, the stale model:** Six months without retraining costs +7.3% MAE (194.6 vs 181.4). Against the seasonal expectation the WAPE is 1.31×, so the rule now fires and the action is retrain (monthly retrain recovers 178.5). Before D24 it stayed quiet (against the single 0.202 it was 0.9×). Treat this with care: S0 sits at 1.22× and S1 at 1.31× against a 1.25× line, so the separation between a healthy and a stale model is real but narrow, and the 6-month decay is caught partly because Aug–Oct is a window where the expectation (0.137) is low.
- **S2, a different season:** The model still works in winter (MAE 44.9, against 113.6 for naive). WAPE is structurally higher when counts are small (0.202), and the seasonal expectation for Dec–Feb is 0.201, so the rule no longer fires: the false positive is gone. Caveat: the S2 model was trained only to 2025-12 and has never seen a winter, so it has no winter table of its own; the scenario uses the production model's table (CV on rows before 2026-08-01, which scores every month out of sample). In real operation the champion's own table is used.
- **S3/S4, sensor faults (the class's A and A+B):** Error rises step by step (181 → 315 → 607). Every rule fires, the prediction drifts, and the model becomes worse than naive. The right response is to **fix the input pipeline**, not to retrain: retraining on corrupt data would teach the model the fault. The validation gate (D23) now enforces that: both are caught before any retrain (temperature mean −1.54 SD from last year's same window; S4 also has 0% dry hours against 92%), the action is `blocked`, and the "MAE after remedy" is the fixed-data error.
- **S5, a real demand shock:** Because the model sees `lag_24` and `lag_168` and is trained on a log scale, a 30% level shift mostly feeds through into the forecast within a week. WAPE stays at 0.168 against 0.165 expected, so the error rule correctly stays quiet. The drift + prediction-drift rule fires, since lags and predictions shifted together, and retraining improves MAE by another 3.3% (128.3 → 124.1).


---

## Phase 6: Data validation and seasonal expectation

### D23. Data validation gate before retraining (`src/validate.py`)
- **Decision:** `validate_hourly()` runs on the hourly table before any retrain. The Prefect training flow runs it right after ingest and stops (the flow fails, nothing trains) if it fails. The monitoring flow never starts a retrain when the window's data fails; it reports `action = blocked`.
- **Checks:** *structure (whole table):* all columns, no missing values, hourly timestamps without gaps or duplicates, rides non-negative whole numbers, no run of more than 12 zero-ride hours (an ingest outage; the real data's longest is 2), weather inside physical limits. *Statistics (window vs the same window 52 weeks earlier, the same reference as the drift monitor):* a weather column that never changes, the dry-hour share of precipitation falling below half the reference's, and a window mean more than 1.0 reference standard deviations from the reference mean.
- **Thresholds from the data:** natural year-over-year shifts of 3-month weather means were at most 0.42 SD across the 10 windows we could compare, the −10 °C fault is 1.54 SD, and real windows have 77–92% dry hours. 1.0 SD is a judgment between the two; with a single year of overlap the natural range is thinly measured.
- **Not checked on purpose:** the level of rides. A 30% fall may be a real demand shock (S5), which drift monitoring and retraining should handle; validation passes it.
- **Tested:** it passes the real windows and S5, and fails the temperature fault, the temperature + rain fault, a stuck wind sensor, humidity above 100%, a 48 h zero-ride outage, a missing week, a missing value, duplicate timestamps and a missing column. **Known gap:** a mild offset (+5 °C, 0.5 SD) passes, because it is inside natural variation.
- **Alternatives:** Great Expectations / pandera (more machinery than ten checks need); a model-based anomaly detector (can't explain why it failed).

### D24. Seasonal expected WAPE (`train.seasonal_wape_table`)
- **Problem:** the error rule compared live WAPE with one number, the WAPE at promotion. WAPE depends on volume: quiet winter months have a higher WAPE for the same model (S2: 0.202 vs 0.146 expected), so the rule false-alarmed every winter.
- **Decision:** at training time, run the same expanding-window CV as the tuning (D6; four ~3-month validation blocks covering every calendar month once, always scored by a model that never saw them), using training rows only, and compute WAPE per calendar month. The table is logged as `seasonal_wape.json` on the run and as the `seasonal_wape` tag on the registered version. The monitor takes the expected WAPE for a window as the table's months weighted by that window's actual rides, which is exact because WAPE is total error over total rides. It falls back to the single promotion WAPE if a version has no table.
- **Evidence (production champion):** expected WAPE is 0.24–0.25 in Dec/Jan and 0.13–0.15 in Aug–Oct.
- **Effect:** S2's false positive is gone (0.202 vs 0.201 expected). S1 now fires (D22).
- **Limits:** one year of CV gives one observation per month, so single months are noisy. Early CV folds train on less data, so they are pessimistic. The expectation for Aug–Oct (0.137) is below what the healthy champion actually scored on the 2026 test window (0.166; wetter and busier than 2025), so the healthy window is already at 1.22× on a 1.25× rule. If this rule produces false alarms in practice, raise the tolerance or widen the table with more years rather than removing the seasonal term.

---

## Reproduce

```bash
python src/ingest.py
python src/tune.py              # ~25 min; writes reports/tuning_results.csv, best_spec.json
python src/tune.py --evaluate-only
python src/train.py --baseline --register
python src/pipeline.py          # registers the tuned model, promotes it, monitors
python src/validate.py        # data validation gate on the newest 3 months
python src/scenarios.py
```

Versions tested: Python 3.11.5, pandas 2.2.3, numpy 2.4.6, xgboost 3.2.0, lightgbm 4.7.0, scikit-learn 1.9.1, mlflow 3.18.0, prefect 3.9.6, optuna 5.1.0, evidently 0.7.23, fastapi 0.165.0.
