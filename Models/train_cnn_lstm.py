"""
Trains and evaluates the CNN-LSTM model: same sequence data, split, and
evaluation as train_lstm.py, but a Conv1D layer first extracts local
(short-term) temporal patterns before the LSTM layer learns the
longer-range dependency (Dataset Documentation section 14.4).

NOTE: This script is written to be run manually later, e.g.:
    python "train_cnn_lstm.py"
It has NOT been executed as part of writing it.

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from sequence_utils import (
    load_full_grid, build_sequences, chronological_split_sequences,
    chronological_train_val_split, scale_sequences, SEQUENCE_LENGTH,
)
from dl_common import build_cnn_lstm, train_and_evaluate

MODEL_NAME = "cnn_lstm"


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

    model, attention_model = build_cnn_lstm(SEQUENCE_LENGTH, X_train.shape[-1])
    train_and_evaluate(
        MODEL_NAME, model, X_train, y_train, X_val, y_val, X_test, meta_test,
        attention_model=attention_model,
    )


if __name__ == "__main__":
    main()
