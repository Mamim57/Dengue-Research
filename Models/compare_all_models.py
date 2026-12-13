"""
Reads every model's saved metrics.json (both XGBoost regression
variants + the 5 deep learning models) and prints/saves one
consolidated comparison table -- the "pick the best model" step
(Dataset Documentation section 14 / thesis report Table 4.4). Whichever
model comes out on top here is the one to carry forward as the final
reported result with its SHAP/attention explanation as the main XAI
discussion.

Caveat worth keeping in the thesis write-up: the XGBoost models are
evaluated on individual (division, month) rows from Model_Ready_Dataset
.csv, while the deep learning models are evaluated on 6-month windows
from Monthly_Features_Full.csv that additionally require 6 GAP-FREE
consecutive months before the target -- so n_test differs between them
and the exact test set isn't pixel-identical. Both still use the same
chronological (never random) split rule and the same evaluation period
philosophy, so the comparison is still fair in spirit, just not on an
row-for-row identical sample.

Run this only AFTER train_xgboost.py and all five train_<model>.py
scripts have been run at least once.

NOTE: This script is written to be run manually later, e.g.:
    python "compare_all_models.py"
It has NOT been executed as part of writing it.
"""

import json
import pandas as pd
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

DIV_DIR = RESULTS_DIR / "with_division"
MODEL_SOURCES = {
    "XGBoost (raw cases)": RESULTS_DIR / "xgboost" / "regression_metrics.json",
    "XGBoost (incidence-based)": RESULTS_DIR / "xgboost" / "regression_incidence_metrics.json",
    # original setup of the defence draft (no division input, seed 42)
    "LSTM": RESULTS_DIR / "lstm" / "metrics.json",
    "GRU": RESULTS_DIR / "gru" / "metrics.json",
    "CNN-LSTM": RESULTS_DIR / "cnn_lstm" / "metrics.json",
    "Attention-LSTM": RESULTS_DIR / "attention_lstm" / "metrics.json",
    "Attention-ConvLSTM": RESULTS_DIR / "attention_convlstm" / "metrics.json",
    # with the division one-hot input (seed 42)
    "LSTM + division": DIV_DIR / "lstm" / "metrics.json",
    "GRU + division": DIV_DIR / "gru" / "metrics.json",
    "CNN-LSTM + division": DIV_DIR / "cnn_lstm" / "metrics.json",
    "Attention-LSTM + division": DIV_DIR / "attention_lstm" / "metrics.json",
    "Attention-ConvLSTM + division": DIV_DIR / "attention_convlstm" / "metrics.json",
    # final model
    "GRU + division (5-seed ensemble)": DIV_DIR / "gru_ensemble" / "metrics.json",
}


def main():
    rows = []
    for name, path in MODEL_SOURCES.items():
        if not path.exists():
            print(f"[skip] {name}: {path} not found yet (run its training script first)")
            continue
        with open(path) as f:
            m = json.load(f)
        rows.append({
            "model": name,
            "MAE": m.get("MAE"),
            "RMSE": m.get("RMSE"),
            "MAPE": m.get("MAPE"),
            "R2": m.get("R2"),
            "n_test": m.get("n_test"),
        })

    if not rows:
        print("No model results found yet. Run the training scripts first.")
        return

    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    print(table.to_string(index=False))

    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print(f"\nSaved comparison table -> {RESULTS_DIR / 'model_comparison.csv'}")
    print(f"Best model by RMSE: {table.iloc[0]['model']}")


if __name__ == "__main__":
    main()
