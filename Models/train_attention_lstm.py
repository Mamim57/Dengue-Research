"""
Trains and evaluates the Attention-LSTM model: an LSTM layer processes
the SEQUENCE_LENGTH months of input, then a learned attention layer
decides how much weight each of those past months gets when forming the
prediction (Dataset Documentation section 14.5). This is the first
explainable deep learning model in the pipeline -- after training, the
attention weights themselves are saved and plotted as the XAI output
(Models/results/attention_lstm/attention_importance.png), showing which
past months the model actually relied on.

NOTE: This script is written to be run manually later, e.g.:
    python "train_attention_lstm.py"
It has NOT been executed as part of writing it.

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from sequence_utils import (
    load_full_grid, build_sequences, chronological_split_sequences,
    chronological_train_val_split, scale_sequences, SEQUENCE_LENGTH,
)
from dl_common import build_attention_lstm, train_and_evaluate

MODEL_NAME = "attention_lstm"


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

    model, attention_model = build_attention_lstm(SEQUENCE_LENGTH, X_train.shape[-1])
    train_and_evaluate(
        MODEL_NAME, model, X_train, y_train, X_val, y_val, X_test, meta_test,
        attention_model=attention_model,
    )


if __name__ == "__main__":
    main()
