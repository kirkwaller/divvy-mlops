"""
tune.py - Pick features, objective and hyperparameters by time-series CV.

Run from anywhere:   python src/tune.py            (full run, about 20-30 min)
                     python src/tune.py --quick    (small budget, smoke test)
Output:              reports/tuning_results.csv    (every experiment, CV scores)
                     reports/best_spec.json        (the winning spec)
                     MLflow experiment "divvy-demand-tuning" (one parent run,
                     every experiment/trial as a nested run)

The test period (>= 2026-08-01) is NEVER used here for any choice.
All scoring is TimeSeriesSplit CV inside the training period: 4 folds, each
validating on the next ~3 months (2208 hours, same size as the test set).
Only after the winner is fixed do we score it once on the test set.

Stages
  1. Reference:  teammate's FLAML XGBoost config, original 10 features.
  2. Features:   greedy forward selection over the extra feature groups
                 (keep a group only if CV MAE improves by > MIN_GAIN).
  3. Objective:  squared / absolute / pseudo-Huber error, with and without log1p target.
  4. Search:     Optuna (TPE + median pruning per fold) over XGBoost and LightGBM.
Winner = lowest mean CV MAE over every experiment.
"""
import argparse
import json
import time

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from features import ALL_FEATURES, FEATURE_GROUPS, ROOT, TARGET, build_features, load_hourly, mae, rmse, split
from train import ARTIFACT_DIR, BASELINE_SPEC, fit_predict, setup_mlflow, train

# ---- Config -----------------------------------------------------------------
TUNING_EXPERIMENT = "divvy-demand-tuning"
N_SPLITS = 4
FOLD_HOURS = 2208          # ~3 months, same length as the test set
MIN_GAIN = 0.0025          # keep a feature group only if CV MAE drops by > 0.25%
SEARCH_TRIALS = 60         # per model family
SEARCH_TIMEOUT = 8 * 60    # seconds per model family

# ---- Paths --------------------------------------------------------------------
REPORTS_DIR = ROOT / "reports"

RESULTS: list[dict] = []   # every experiment, written to reports/tuning_results.csv


def cv_score(spec: dict, train_df: pd.DataFrame, trial: optuna.Trial | None = None) -> dict:
    """Mean MAE/RMSE over time-series folds inside the training period."""
    folds = TimeSeriesSplit(n_splits=N_SPLITS, test_size=FOLD_HOURS)
    maes, rmses = [], []
    for i, (tr_idx, va_idx) in enumerate(folds.split(train_df)):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        _, pred = fit_predict(spec, tr, va)
        maes.append(mae(va[TARGET], pred))
        rmses.append(rmse(va[TARGET], pred))
        if trial is not None:  # let Optuna stop clearly bad trials early
            trial.report(float(np.mean(maes)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return {"cv_mae": float(np.mean(maes)), "cv_rmse": float(np.mean(rmses)),
            **{f"fold{i}_mae": m for i, m in enumerate(maes)}}


def run_experiment(stage: str, name: str, spec: dict, train_df: pd.DataFrame,
                   trial: optuna.Trial | None = None) -> float:
    """Score a spec by CV, log it as a nested MLflow run, remember the result."""
    start = time.time()
    with mlflow.start_run(run_name=f"{stage}:{name}", nested=True):
        mlflow.set_tag("stage", stage)
        mlflow.log_params({
            "model": spec["kind"], "objective": spec["objective"],
            "log_target": spec["log_target"], "features": ",".join(spec["features"]),
            "n_features": len(spec["features"]),
            **{f"{spec['kind']}_{k}": v for k, v in spec["params"].items()},
        })
        scores = cv_score(spec, train_df, trial)
        mlflow.log_metrics(scores)
    RESULTS.append({"stage": stage, "name": name, **scores, "seconds": round(time.time() - start, 1),
                    "spec": json.dumps(spec)})
    print(f"  {stage:10s} {name:38s} CV MAE {scores['cv_mae']:7.2f}  RMSE {scores['cv_rmse']:7.2f}")
    return scores["cv_mae"]


# ---- Stages -------------------------------------------------------------------
def stage_features(base: dict, train_df: pd.DataFrame, base_mae: float) -> tuple[dict, float]:
    """Greedy forward selection over FEATURE_GROUPS."""
    best, best_mae = base, base_mae
    for group, cols in FEATURE_GROUPS.items():
        cand = {**best, "features": best["features"] + cols}
        score = run_experiment("features", f"+{group}", cand, train_df)
        if score < best_mae * (1 - MIN_GAIN):
            best, best_mae = cand, score
            print(f"    keep {group}")
    return best, best_mae


def stage_objective(base: dict, train_df: pd.DataFrame, base_mae: float) -> tuple[dict, float]:
    """Loss function and target transform on the selected features."""
    best, best_mae = base, base_mae
    for objective in ["squared", "absolute", "huber"]:
        for log in [False, True]:
            if objective == base["objective"] and log == base["log_target"]:
                continue  # already scored
            cand = {**best, "objective": objective, "log_target": log}
            score = run_experiment("objective", f"{objective}{'+log1p' if log else ''}", cand, train_df)
            if score < best_mae:
                best, best_mae = cand, score
    return best, best_mae


def xgb_space(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 4000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_leaves": trial.suggest_int("max_leaves", 8, 128, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-3, 20, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }


def lgbm_space(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 4000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }


def stage_search(kind: str, base: dict, train_df: pd.DataFrame, n_trials: int, timeout: int):
    """Optuna search for one model family on the selected features/objective.
    Objective and log target are searched too, restricted to the two that did best."""
    space = xgb_space if kind == "xgboost" else lgbm_space
    objectives = top_objectives()

    def objective(trial: optuna.Trial) -> float:
        obj, log = objectives[trial.suggest_categorical("loss", list(range(len(objectives))))]
        spec = {"kind": kind, "objective": obj, "log_target": log,
                "features": base["features"], "params": space(trial)}
        return run_experiment(f"search-{kind}", f"trial{trial.number}", spec, train_df, trial)

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    print(f"  {kind}: {len(study.trials)} trials, best CV MAE {study.best_value:.2f}")


def top_objectives() -> list[tuple[str, bool]]:
    """The two best (objective, log_target) pairs from the objective stage."""
    df = pd.DataFrame([r for r in RESULTS if r["stage"] in ("objective", "features", "reference")])
    pairs = []
    for spec in df.sort_values("cv_mae")["spec"]:
        s = json.loads(spec)
        pair = (s["objective"], s["log_target"])
        if pair not in pairs:
            pairs.append(pair)
    return pairs[:2]


# ---- Main ---------------------------------------------------------------------
def main(quick: bool = False) -> dict:
    df = load_hourly()
    # Same rows for every candidate (first 672h dropped), test period never touched
    train_df, test_df = split(build_features(df, ALL_FEATURES))
    print(f"CV on train only: {len(train_df)} rows, {train_df['time'].min()} -> {train_df['time'].max()}")

    setup_mlflow()  # creates the main experiment if needed
    if mlflow.get_experiment_by_name(TUNING_EXPERIMENT) is None:
        mlflow.create_experiment(TUNING_EXPERIMENT, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(TUNING_EXPERIMENT)

    trials, timeout = (4, 60) if quick else (SEARCH_TRIALS, SEARCH_TIMEOUT)
    with mlflow.start_run(run_name="tune-quick" if quick else "tune"):
        mlflow.log_params({"n_splits": N_SPLITS, "fold_hours": FOLD_HOURS, "min_gain": MIN_GAIN,
                           "search_trials": trials, "search_timeout_s": timeout})

        print("Stage 1: reference")
        ref = {**BASELINE_SPEC}
        if quick:  # fewer trees so the smoke test runs in a couple of minutes
            ref["params"] = {**ref["params"], "n_estimators": 300, "learning_rate": 0.2}
        ref_mae = run_experiment("reference", "teammate FLAML xgboost", ref, train_df)

        print("Stage 2: features")
        best, best_mae = stage_features(ref, train_df, ref_mae)

        print("Stage 3: objective")
        best, best_mae = stage_objective(best, train_df, best_mae)

        print("Stage 4: hyperparameter search")
        for kind in ["xgboost", "lightgbm"]:
            stage_search(kind, best, train_df, trials, timeout)

        results = pd.DataFrame(RESULTS).sort_values("cv_mae").reset_index(drop=True)
        winner = json.loads(results.loc[0, "spec"])
        mlflow.log_metrics({"reference_cv_mae": ref_mae, "best_cv_mae": results.loc[0, "cv_mae"]})

        REPORTS_DIR.mkdir(exist_ok=True)
        results.to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
        (REPORTS_DIR / "best_spec.json").write_text(json.dumps(winner, indent=2))
        mlflow.log_artifact(str(REPORTS_DIR / "tuning_results.csv"))
        mlflow.log_artifact(str(REPORTS_DIR / "best_spec.json"))

    print(f"\nWinner ({results.loc[0, 'stage']}:{results.loc[0, 'name']}): "
          f"CV MAE {results.loc[0, 'cv_mae']:.2f} vs reference {ref_mae:.2f}")

    # ---- One look at the test set, only now that the choice is fixed ----
    if quick:
        return {"winner": winner}
    out = evaluate(winner)
    return {"winner": winner, "cv_mae": results.loc[0, "cv_mae"], "reference_cv_mae": ref_mae, **out}


def evaluate(winner: dict) -> dict:
    """Score the teammate's config and the winner once on the test period."""
    mlflow.set_experiment("divvy-demand")
    before = train(spec=BASELINE_SPEC, run_name="test-before (teammate config)")
    after = train(spec=winner, run_name="test-after (tuned winner)")
    print(f"Test before: MAE {before['mae']:.1f}  RMSE {before['rmse']:.1f}")
    print(f"Test after:  MAE {after['mae']:.1f}  RMSE {after['rmse']:.1f}")
    return {"before": before, "after": after}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny search budget for a smoke test")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="skip tuning; score reports/best_spec.json on the test set")
    args = parser.parse_args()
    if args.evaluate_only:
        setup_mlflow()
        evaluate(json.loads((REPORTS_DIR / "best_spec.json").read_text()))
    else:
        main(args.quick)
