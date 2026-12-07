"""
Trains and evaluates the GRU model: same sequence data, split, and
evaluation as train_lstm.py, but with a GRU recurrent layer instead of
LSTM (simpler gating, often competitive on small datasets -- Dataset
Documentation section 14.3).

NOTE: This script is written to be run manually later, e.g.:
    python "train_gru.py"
It has NOT been executed as part of writing it.

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

import joblib
from pathlib import Path

from sequence_utils import (
    load_full_grid, build_sequences, chronological_split_sequences,
    chronological_train_val_split, scale_sequences, SEQUENCE_LENGTH,
)
from dl_common import build_gru, train_and_evaluate, RESULTS_BASE_DIR

MODEL_NAME = "gru"


def main():
    df = load_full_grid()
    X, y, meta = build_sequences(df, seq_len=SEQUENCE_LENGTH)
    print(f"Built {len(X)} sequences (seq_len={SEQUENCE_LENGTH}) from the full calendar grid.")

    X_train_full, y_train_full, meta_train_full, X_test, y_test, meta_test = \
        chronological_split_sequences(X, y, meta, test_fraction=0.2)

    X_train, y_train, X_val, y_val = chronological_train_val_split(
        X_train_full, y_train_full, meta_train_full, val_fraction=0.15
    )

    X_train, X_val, X_test, scaler = scale_sequences(X_train, X_val, X_test)

    # Saved alongside the model so a downstream consumer (e.g. the
    # Streamlit demo in Website/app.py) can preprocess a NEW input
    # sequence the exact same way this training run did, instead of
    # fitting a different scaler on whatever data happens to be loaded
    # at prediction time.
    results_dir = RESULTS_BASE_DIR / MODEL_NAME
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, results_dir / "scaler.joblib")

    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    if len(X_train) == 0 or len(X_test) == 0:
        raise RuntimeError(
            "Not enough gap-free sequences to train/test -- see build_sequences()."
        )

    model, attention_model = build_gru(SEQUENCE_LENGTH, X_train.shape[-1])
    train_and_evaluate(
        MODEL_NAME, model, X_train, y_train, X_val, y_val, X_test, meta_test,
        attention_model=attention_model,
    )


if __name__ == "__main__":
    main()
