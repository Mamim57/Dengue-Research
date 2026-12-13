"""
Like-for-like comparison of XGBoost and the deep models on the SAME
(division, target month) pairs (answers "XGBoost is tested on
Jul 2025-Jun 2026 but the deep models on Oct 2025-Jul 2026 -- is that
correct?").

Both approaches use the same rule -- the most recent 20% of calendar
periods are held out -- but:
  * XGBoost rows are indexed by their INPUT month (features of month t,
    target = cases in month t+1), so its "Jul 2025-Jun 2026" rows are
    really TARGET months Aug 2025-Jul 2026 (90 rows).
  * A deep-model window needs 6 gap-free input months, so its test set is
    target months Oct 2025-Jul 2026 and skips months whose window would
    cross a reporting gap (66 rows).
This script shifts XGBoost to target months and scores every model on
the intersection of the two test sets only.

Output: Models/results/same_month_comparison.csv
Run after train_xgboost.py, the train_<model>.py scripts and
train_gru_ensemble.py:
    python compare_same_months.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RESULTS_DIR = Path(__file__).resolve().parent / "results"
KEYS = ["division", "year", "month"]

DL_SOURCES = {
    "GRU (original, no division)": RESULTS_DIR / "gru" / "predictions.csv",
    "GRU + division (seed 42)": RESULTS_DIR / "with_division" / "gru" / "predictions.csv",
    "GRU + division (5-seed ensemble)": RESULTS_DIR / "with_division" / "gru_ensemble" / "predictions.csv",
}


def xgb_by_target_month() -> pd.DataFrame:
    x = pd.read_csv(RESULTS_DIR / "xgboost" / "predictions_regression_incidence.csv")
    period = x["year"] * 12 + (x["month"] - 1) + 1  # input month -> next (target) month
    x["year"], x["month"] = period // 12, period % 12 + 1
    return x


def score(actual, pred) -> dict:
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "R2": r2_score(actual, pred),
    }


def main():
    xgb = xgb_by_target_month()
    print(f"XGBoost test target months: {xgb.year.iloc[0]}-{xgb.month.iloc[0]:02d} .. "
          f"{xgb.year.iloc[-1]}-{xgb.month.iloc[-1]:02d}  (rows: {len(xgb)})")

    rows = [{"model": "XGBoost (incidence-based)", "rows": "all 90 XGBoost test rows",
             "n": len(xgb), **score(xgb.actual_next_month_cases, xgb.predicted_next_month_cases)}]

    common = None
    for name, path in DL_SOURCES.items():
        if not path.exists():
            print(f"[skip] {name}: {path} not found")
            continue
        dl = pd.read_csv(path)
        m = dl.merge(xgb, on=KEYS, suffixes=("_dl", "_xgb"))
        # same months must carry the same actual case count in both files
        assert np.allclose(m.actual_next_month_cases_dl, m.actual_next_month_cases_xgb), name
        if common is None:
            common = m
            rows.append({"model": "XGBoost (incidence-based)", "rows": "same pairs as deep models",
                         "n": len(m), **score(m.actual_next_month_cases_xgb, m.predicted_next_month_cases_xgb)})
        rows.append({"model": name, "rows": "same pairs as deep models", "n": len(m),
                     **score(m.actual_next_month_cases_dl, m.predicted_next_month_cases_dl)})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "same_month_comparison.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"\nSaved -> {RESULTS_DIR / 'same_month_comparison.csv'}")


if __name__ == "__main__":
    main()
