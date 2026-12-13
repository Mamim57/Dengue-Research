"""
Trains and evaluates the XGBoost benchmark models (Dataset Documentation
section 14.1 / thesis report Table 4.4):
  - Regression:     predict next_month_dengue_cases
  - Classification: predict outbreak_next_month

This is the FIRST model trained on purpose. Since it is fast, doesn't
need sequence windowing, and gives a clear feature-importance readout,
it acts as both the project's ML benchmark AND a sanity check that the
features/targets from 05_feature_engineering.py are actually usable
before investing time in the deep learning models (LSTM, GRU, CNN-LSTM,
Attention-LSTM, Attention-ConvLSTM), which come next.

Uses a chronological (time-based) train/test split -- never a random
shuffle -- because dengue forecasting is a time-series problem.

Outputs (under Models/results/xgboost/):
  regression_metrics.json, classification_metrics.json
  predictions_regression.csv        (actual vs predicted, for plotting)
  shap_summary_regression.png       (XAI: which features drove case-count predictions)
  shap_summary_classification.png   (XAI: which features drove outbreak predictions)

NOTE: This script is written to be run manually later, e.g.:
    python "train_xgboost.py"
It has NOT been executed as part of writing it.

Requires: pandas, numpy, scikit-learn, xgboost, shap, matplotlib
    pip install pandas numpy scikit-learn xgboost shap matplotlib
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no GUI needed; just save PNGs
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
import shap

from data_utils import (
    load_model_ready, build_feature_matrix, chronological_split,
    TARGET_REGRESSION, TARGET_REGRESSION_INCIDENCE, TARGET_CLASSIFICATION,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "xgboost"
FULL_GRID_PATH = Path(__file__).resolve().parent.parent / "Datasets" / "Monthly_Features_Full.csv"
OUTBREAK_PERCENTILE = 0.75

# XGBoost's result depends slightly on the number of CPU threads (row/
# column subsampling and histogram building are split per thread), so
# n_jobs=-1 gives different numbers on machines with different core
# counts. Fixed to 4 -- the setting that reproduces the original results
# exactly (incidence R2 0.777, MAE 386) on any machine.
XGB_N_JOBS = 4

# Outbreak label threshold.
#   "train_only" (default): each division's 75th percentile of monthly
#       dengue_cases is computed from TRAINING months only, so nothing
#       from the test period influences the labels the model is scored
#       against (fix requested at the pre-defence review).
#   "full_history": the original label from 05_feature_engineering.py
#       (percentile over ALL months, incl. the test months). Kept only to
#       reproduce the numbers in the first draft:
#           python train_xgboost.py --full-history-threshold
THRESHOLD_MODE = "train_only"


def train_only_outbreak_thresholds(train: pd.DataFrame) -> pd.Series:
    """Per-division 75th percentile of monthly dengue_cases, using only
    months up to the last TRAINING target month (the month after the
    last training input row -- its case count is that row's label, so it
    is already training information). Same data source and percentile
    as 05_feature_engineering.py, just restricted in time."""
    grid = pd.read_csv(FULL_GRID_PATH)
    last_train_target = int((train["year"] * 12 + train["month"]).max()) + 1
    in_train = (grid["year"] * 12 + grid["month"]) <= last_train_target
    return grid[in_train].groupby("division")["dengue_cases"].quantile(OUTBREAK_PERCENTILE)


def relabel_outbreak(d: pd.DataFrame, thresholds: pd.Series) -> pd.DataFrame:
    d = d.copy()
    y = (d["next_month_dengue_cases"] > d["division"].map(thresholds)).astype(float)
    y[d["next_month_dengue_cases"].isna()] = np.nan
    d[TARGET_CLASSIFICATION] = y
    return d


def period_range_label(df: pd.DataFrame) -> str:
    """Actual earliest/latest calendar month present, taken from the
    SAME row (not independent min(year)/min(month), which can pick two
    different rows and print a misleading, seemingly-overlapping range)."""
    period = df["year"] * 12 + df["month"]
    first = df.loc[period.idxmin()]
    last = df.loc[period.idxmax()]
    return f"{int(first['year'])}-{int(first['month']):02d} to {int(last['year'])}-{int(last['month']):02d}"


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0  # avoid division by zero for months with 0 actual cases
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def run_regression(train: pd.DataFrame, test: pd.DataFrame):
    X_train, y_train = build_feature_matrix(train), train[TARGET_REGRESSION]
    X_test, y_test = build_feature_matrix(test), test[TARGET_REGRESSION]
    # Align columns in case a division/category present in one split is
    # absent from the other (e.g. a division with no rows in test).
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    # Dengue case counts are heavily right-skewed (many low-case months,
    # a few outbreak months with counts an order of magnitude higher --
    # e.g. Dhaka 2023). Training directly on raw counts lets those
    # outbreak months dominate the loss and inflates RMSE/MAPE. Training
    # on log1p(cases) instead is the standard fix for this kind of
    # skewed count data; predictions are converted back with expm1
    # before any metric is computed, so metrics stay in real case units.
    y_train_log = np.log1p(y_train)

    model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=XGB_N_JOBS,
    )
    model.fit(X_train, y_train_log)
    pred_log = model.predict(X_test)
    pred = np.clip(np.expm1(pred_log), a_min=0, a_max=None)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "MAPE": mape(y_test, pred),
        "R2": float(r2_score(y_test, pred)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "regression_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Regression metrics:", metrics)

    out = test[["division", "year", "month"]].copy()
    out["actual_next_month_cases"] = y_test.values
    out["predicted_next_month_cases"] = pred
    out.to_csv(RESULTS_DIR / "predictions_regression.csv", index=False)

    # Per-division breakdown -- pooled MAE/RMSE can be dominated by a
    # single high-case division (e.g. Dhaka); this shows whether error
    # is spread evenly or concentrated, which matters for a thesis
    # framed around division-wise forecasting.
    def _div_metrics(d: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "MAE": mean_absolute_error(d["actual_next_month_cases"], d["predicted_next_month_cases"]),
            "RMSE": np.sqrt(mean_squared_error(d["actual_next_month_cases"], d["predicted_next_month_cases"])),
            "n": len(d),
        })

    per_div = out.groupby("division")[["actual_next_month_cases", "predicted_next_month_cases"]].apply(_div_metrics).reset_index()
    per_div.to_csv(RESULTS_DIR / "regression_metrics_by_division.csv", index=False)
    print("Per-division regression error:")
    print(per_div.to_string(index=False))

    # --- XAI: SHAP feature importance for the regression model ---
    # Values are in log1p(cases) space (the model's native output space)
    # -- still valid for ranking which features matter most, just not
    # directly additive in raw case-count units.
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_summary_regression.png", dpi=150)
    plt.close()

    return model, metrics


def run_regression_incidence(train: pd.DataFrame, test: pd.DataFrame):
    """Alternative regression model: predicts next_month_incidence_per_100k
    (population-normalized) instead of raw next_month_dengue_cases.
    Predictions are converted back to case counts (cases = incidence /
    100000 * population_2022) so its accuracy can be compared directly,
    in the same units, against run_regression()'s raw-count model."""
    X_train = build_feature_matrix(train)
    y_train_inc = train[TARGET_REGRESSION_INCIDENCE]
    X_test = build_feature_matrix(test)
    y_test_inc = test[TARGET_REGRESSION_INCIDENCE]
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    y_train_log = np.log1p(y_train_inc)

    model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=XGB_N_JOBS,
    )
    model.fit(X_train, y_train_log)
    pred_log = model.predict(X_test)
    pred_incidence = np.clip(np.expm1(pred_log), a_min=0, a_max=None)

    incidence_metrics = {
        "MAE_incidence": float(mean_absolute_error(y_test_inc, pred_incidence)),
        "RMSE_incidence": float(np.sqrt(mean_squared_error(y_test_inc, pred_incidence))),
        "R2_incidence": float(r2_score(y_test_inc, pred_incidence)),
    }

    # Convert back to case counts for a like-for-like comparison with
    # the raw-count model.
    population = test["population_2022"].to_numpy()
    pred_cases = pred_incidence / 100000 * population
    actual_cases = test[TARGET_REGRESSION].to_numpy()

    metrics = {
        "MAE": float(mean_absolute_error(actual_cases, pred_cases)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_cases, pred_cases))),
        "MAPE": mape(actual_cases, pred_cases),
        "R2": float(r2_score(actual_cases, pred_cases)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        **incidence_metrics,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "regression_incidence_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Regression metrics (incidence-based model, converted to case counts):", metrics)

    out = test[["division", "year", "month"]].copy()
    out["actual_next_month_cases"] = actual_cases
    out["predicted_next_month_cases"] = pred_cases
    out.to_csv(RESULTS_DIR / "predictions_regression_incidence.csv", index=False)

    def _div_metrics(d: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "MAE": mean_absolute_error(d["actual_next_month_cases"], d["predicted_next_month_cases"]),
            "RMSE": np.sqrt(mean_squared_error(d["actual_next_month_cases"], d["predicted_next_month_cases"])),
            "n": len(d),
        })

    per_div = out.groupby("division")[["actual_next_month_cases", "predicted_next_month_cases"]].apply(_div_metrics).reset_index()
    per_div.to_csv(RESULTS_DIR / "regression_incidence_metrics_by_division.csv", index=False)
    print("Per-division regression error (incidence-based model, in case-count units):")
    print(per_div.to_string(index=False))

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_summary_regression_incidence.png", dpi=150)
    plt.close()

    return model, metrics


def run_classification(train: pd.DataFrame, test: pd.DataFrame):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if THRESHOLD_MODE == "train_only":
        thresholds = train_only_outbreak_thresholds(train)
        train, test = relabel_outbreak(train, thresholds), relabel_outbreak(test, thresholds)
        thresholds.round(1).rename("threshold_cases").to_csv(RESULTS_DIR / "outbreak_thresholds_train_only.csv")
        print("Outbreak thresholds (train months only):", thresholds.round(0).to_dict())

    # A handful of rows may lack an outbreak label (target's own
    # next-month value was missing) -- drop just for this task.
    train_c = train.dropna(subset=[TARGET_CLASSIFICATION])
    test_c = test.dropna(subset=[TARGET_CLASSIFICATION])

    X_train = build_feature_matrix(train_c)
    y_train = train_c[TARGET_CLASSIFICATION].astype(int)
    X_test = build_feature_matrix(test_c)
    y_test = test_c[TARGET_CLASSIFICATION].astype(int)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    model = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=XGB_N_JOBS,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": float(accuracy_score(y_test, pred)),
        "Precision": float(precision_score(y_test, pred, zero_division=0)),
        "Recall": float(recall_score(y_test, pred, zero_division=0)),
        "F1": float(f1_score(y_test, pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_test, proba)) if y_test.nunique() > 1 else None,
        "n_train": int(len(train_c)),
        "n_test": int(len(test_c)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
        "threshold_mode": THRESHOLD_MODE,
        "TP": int(((pred == 1) & (y_test == 1)).sum()),
        "FN": int(((pred == 0) & (y_test == 1)).sum()),
        "FP": int(((pred == 1) & (y_test == 0)).sum()),
        "TN": int(((pred == 0) & (y_test == 0)).sum()),
    }

    # train_only -> classification_metrics.json (the corrected result);
    # full_history -> classification_metrics_full_history.json (draft result)
    suffix = "" if THRESHOLD_MODE == "train_only" else "_full_history"
    with open(RESULTS_DIR / f"classification_metrics{suffix}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Classification metrics:", metrics)

    # --- XAI: SHAP feature importance for the outbreak classifier ---
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"shap_summary_classification{suffix}.png", dpi=150)
    plt.close()

    return model, metrics


def main():
    global THRESHOLD_MODE
    import sys
    if "--full-history-threshold" in sys.argv[1:]:
        THRESHOLD_MODE = "full_history"
    print(f"Outbreak threshold mode: {THRESHOLD_MODE}")
    df = load_model_ready()
    train, test = chronological_split(df, test_fraction=0.2)

    print(f"Total model-ready rows: {len(df)}")
    print(f"Train rows: {len(train)}  |  Test rows: {len(test)}")
    print(f"Train period: {period_range_label(train)}")
    print(f"Test period:  {period_range_label(test)}")

    if len(test) == 0 or len(train) == 0:
        raise RuntimeError(
            "Train or test split is empty -- check Model_Ready_Dataset.csv "
            "has enough rows across enough distinct months."
        )

    _, cases_metrics = run_regression(train, test)
    _, incidence_metrics = run_regression_incidence(train, test)
    run_classification(train, test)

    print("\n=== Regression model comparison (both in case-count units) ===")
    print(f"{'metric':<8} {'raw-cases model':>18} {'incidence-based model':>24}")
    for key in ("MAE", "RMSE", "MAPE", "R2"):
        print(f"{key:<8} {cases_metrics[key]:>18.3f} {incidence_metrics[key]:>24.3f}")
    print(
        "Pick whichever model does better here as the XGBoost result to "
        "report; both are saved under Models/results/xgboost/ either way."
    )


if __name__ == "__main__":
    main()
