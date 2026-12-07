"""
Trains and evaluates the LSTM model: predicts next month's dengue
incidence (converted to case counts for reporting) from the previous
SEQUENCE_LENGTH months of dengue + weather data, per division.

Uses the same chronological (never random) split logic as
train_xgboost.py, on sequences built by sequence_utils.py from the full
calendar grid (so the 2020-2021 reporting gap can never be silently
bridged inside a training window).

NOTE: This script is written to be run manually later, e.g.:
    python "train_lstm.py"
It has NOT been executed as part of writing it.

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
    pip install tensorflow scikit-learn pandas numpy matplotlib
"""

from sequence_utils import (
    load_full_grid, build_sequences, chronological_split_sequences,
    chronological_train_val_split, scale_sequences, SEQUENCE_LENGTH,
)
from dl_common import build_lstm, train_and_evaluate

MODEL_NAME = "lstm"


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

    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    if len(X_train) == 0 or len(X_test) == 0:
        raise RuntimeError(
            "Not enough gap-free sequences to train/test -- see build_sequences()."
        )

    model, attention_model = build_lstm(SEQUENCE_LENGTH, X_train.shape[-1])
    train_and_evaluate(
        MODEL_NAME, model, X_train, y_train, X_val, y_val, X_test, meta_test,
        attention_model=attention_model,
    )


if __name__ == "__main__":
    main()
