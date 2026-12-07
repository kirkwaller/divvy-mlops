"""
scenarios.py - "Change in test dataset": how does the model, the monitor and the
retrain rule react when the data it is scored on changes?

Run from anywhere:   python src/scenarios.py
Output:              reports/scenarios.csv                     (summary table)
                     reports/monitoring/scenario_*.html          (Evidently report per scenario)
                     MLflow experiment "divvy-demand-monitoring" (one run per scenario)

Scenarios (model = MODEL_SPEC from train.py, trained before the window starts)
  S0 baseline        the real test window (Aug-Oct 2026), model trained to 2026-08-01
  S1 stale model     same window, but the model stopped training at 2026-02-01
                     (6 months without retraining)
  S2 winter window   a different season: Dec 2025-Feb 2026, model trained to 2025-12-01
  S3 temp sensor     test window with temperature reported 10 C too low (class scenario "A")
  S4 temp + rain     S3 plus precipitation stuck at +2 mm every hour (class scenario "A+B")
  S5 demand shock    real ridership falls 30% from 2026-08-01 (e.g. a price increase);
                     the lags see it, the model was trained before it

Every scenario's data is checked by validate.py first, and the error rule compares
WAPE with the model's seasonal expected WAPE (per calendar month, from out-of-sample
CV on the production training period, rows before 2026-08-01; see
train.seasonal_wape_table). Caveat: S1 and S2 use models with an earlier cutoff, but
the same table, because a model trained to 2025-12 has never seen a winter and has no
winter table of its own. It describes what the production model expects each season.

Columns
  mae/rmse/wape       error of the model as deployed
  expected_wape       seasonal expectation for the months in the window
  validation_ok       did validate.py pass on the window's data
  action              none / retrain / blocked (rule fired but the data is invalid)
  drift_share         share of monitored columns Evidently flags as drifted
  retrain / reason    the retrain rule from monitor.py
  mae_retrained       error if the model is retrained at the start of every month
                      of the window (rolling cutoff), the remedy the trigger calls for.
                      For S3/S4 the right fix is the data pipeline, not retraining, so
                      "fixed data" = S0's error is shown instead.
"""
import warnings

import numpy as np
import pandas as pd

from features import ALL_FEATURES, ROOT, TARGET, build_features, load_hourly, mae, rmse, wape
from monitor import monitor, reference_window
from train import MODEL_SPEC, make_model, seasonal_wape_table
from validate import validate_hourly

warnings.filterwarnings("ignore")

# ---- Config -----------------------------------------------------------------
TEST_START, TEST_END = "2026-08-01", "2026-11-01"
WINTER_START, WINTER_END = "2025-12-01", "2026-03-01"

# ---- Paths --------------------------------------------------------------------
REPORTS_DIR = ROOT / "reports"


# ---- Helpers ------------------------------------------------------------------
def fit(feat: pd.DataFrame, cutoff, spec: dict = MODEL_SPEC):
    """Train on everything before cutoff; return a predict function."""
    train_df = feat[feat["time"] < pd.Timestamp(cutoff)]
    model = make_model(spec)
    model.fit(train_df[spec["features"]], train_df[TARGET])
    return lambda X: np.clip(model.predict(X[spec["features"]]), 0, None)


def window(feat: pd.DataFrame, start, end) -> pd.DataFrame:
    return feat[(feat["time"] >= pd.Timestamp(start)) & (feat["time"] < pd.Timestamp(end))].copy()


def monthly_retrain_mae(feat: pd.DataFrame, start, end) -> tuple[float, float]:
    """Retrain at the start of every month in [start, end), score that month.
    Returns (MAE, RMSE) over the whole window."""
    ys, ps = [], []
    for month in pd.date_range(start, end, freq="MS", inclusive="left"):
        cur = window(feat, month, month + pd.DateOffset(months=1))
        ys.append(cur[TARGET].to_numpy())
        ps.append(fit(feat, month)(cur))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return mae(y, p), rmse(y, p)


def perturb(df: pd.DataFrame, start, end, **changes) -> pd.DataFrame:
    """Copy of the hourly table with columns changed inside [start, end).
    changes: column=(function of the column's values)."""
    out = df.copy()
    mask = (out["time"] >= pd.Timestamp(start)) & (out["time"] < pd.Timestamp(end))
    for col, fn in changes.items():
        out.loc[mask, col] = fn(out.loc[mask, col])
    return out


def run_scenario(sid: str, title: str, feat_model: pd.DataFrame, feat_current: pd.DataFrame,
                 hourly_current: pd.DataFrame, seasonal: dict,
                 cutoff, start, end, retrain: str = "monthly", fixed_mae=None) -> dict:
    """feat_model: data the model was trained on / knows. feat_current: data it is scored on.
    hourly_current: the raw hourly table behind feat_current, for the validation gate."""
    print(f"{sid}: {title}")
    predict = fit(feat_model, cutoff)
    validation = validate_hourly(hourly_current, start, end)
    current = window(feat_current, start, end)
    reference = reference_window(feat_model, pd.Timestamp(start), pd.Timestamp(end))
    res = monitor(predict, current, reference, MODEL_SPEC["features"],
                  f"scenario_{sid}", float(np.mean(list(seasonal.values()))),
                  seasonal_wape=seasonal, validation=validation)

    if retrain == "monthly":
        res["mae_retrained"], res["rmse_retrained"] = monthly_retrain_mae(feat_current, start, end)
        res["remedy"] = "monthly retrain (rolling cutoff)"
    else:
        res["mae_retrained"], res["rmse_retrained"] = fixed_mae
        res["remedy"] = "fix the data pipeline (= S0 error)"
    res = {"id": sid, "scenario": title, "model_cutoff": str(pd.Timestamp(cutoff).date()), **res}
    print(f"    MAE {res['mae']:.1f}  RMSE {res['rmse']:.1f}  WAPE {res['wape']:.3f} "
          f"(expected {res['expected_wape']:.3f})  drift {res['drift_share']:.2f}\n"
          f"    rule fired={res['retrain']} ({res['reason']})\n"
          f"    validation: {'PASS' if res['validation_ok'] else 'FAIL - ' + res['validation_issues']}\n"
          f"    action={res['action']}  -> after remedy MAE {res['mae_retrained']:.1f}")
    return res


# ---- Main ---------------------------------------------------------------------
def main() -> pd.DataFrame:
    hourly = load_hourly()
    feat = build_features(hourly, ALL_FEATURES)
    # Expected WAPE per calendar month, out-of-sample, production training rows only
    seasonal = seasonal_wape_table(feat[feat["time"] < pd.Timestamp(TEST_START)], MODEL_SPEC)
    print("Seasonal expected WAPE by month:", seasonal, "\n")
    rows = []

    rows.append(run_scenario("S0", "baseline: real test window", feat, feat, hourly, seasonal,
                             TEST_START, TEST_START, TEST_END))
    s0 = (rows[0]["mae"], rows[0]["rmse"])

    rows.append(run_scenario("S1", "stale model (trained to 2026-02-01)", feat, feat, hourly, seasonal,
                             "2026-02-01", TEST_START, TEST_END))

    rows.append(run_scenario("S2", "winter window Dec 2025-Feb 2026", feat, feat, hourly, seasonal,
                             WINTER_START, WINTER_START, WINTER_END))

    cold = perturb(hourly, TEST_START, TEST_END, temperature_2m=lambda s: s - 10)
    rows.append(run_scenario("S3", "temperature sensor -10 C", feat,
                             build_features(cold, ALL_FEATURES), cold, seasonal,
                             TEST_START, TEST_START, TEST_END, retrain="fix", fixed_mae=s0))

    cold_wet = perturb(cold, TEST_START, TEST_END, precipitation=lambda s: s + 2)
    rows.append(run_scenario("S4", "temperature -10 C + rain +2 mm/h", feat,
                             build_features(cold_wet, ALL_FEATURES), cold_wet, seasonal,
                             TEST_START, TEST_START, TEST_END, retrain="fix", fixed_mae=s0))

    shock = perturb(hourly, TEST_START, TEST_END, rides=lambda s: (s * 0.7).round())
    rows.append(run_scenario("S5", "demand shock: rides -30% from 2026-08-01", feat,
                             build_features(shock, ALL_FEATURES), shock, seasonal,
                             TEST_START, TEST_START, TEST_END))

    table = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "scenarios.csv", index=False)
    cols = ["id", "scenario", "mae", "rmse", "wape", "expected_wape", "drift_share",
            "drifted_columns", "prediction_drift", "retrain", "validation_ok", "action",
            "mae_retrained"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 45,
                           "display.float_format", "{:,.3f}".format):
        print(table[cols].to_string(index=False))
    print("\nSaved:", REPORTS_DIR / "scenarios.csv")
    return table


if __name__ == "__main__":
    main()
