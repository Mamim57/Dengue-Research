"""
Trains and evaluates the Attention-ConvLSTM model -- the main proposed
model of the thesis (Dataset Documentation section 14.6). A Conv1D
layer first extracts short-term local patterns across the input months,
an LSTM layer then learns the longer-range temporal dependency, and an
attention layer weighs which of those months mattered most for the
final prediction. Same XAI output as Attention-LSTM: attention weights
saved and plotted per past month
(Models/results/attention_convlstm/attention_importance.png).

Note on the name "ConvLSTM": the original ConvLSTM layer is built for
spatial-temporal GRID data (e.g. video frames) and does not apply to a
single per-division time series of feature vectors. Following common
practice in time-series forecasting literature, this uses Conv1D (a
1-D convolution over the time axis) feeding into an LSTM instead --
this is documented in dl_common.py as well.

NOTE: This script is written to be run manually later, e.g.:
    python "train_attention_convlstm.py"
It has NOT been executed as part of writing it.

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from sequence_utils import (
    load_full_grid, build_sequences, chronological_split_sequences,
    chronological_train_val_split, scale_sequences, SEQUENCE_LENGTH,
)
from dl_common import build_attention_convlstm, train_and_evaluate

MODEL_NAME = "attention_convlstm"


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

    model, attention_model = build_attention_convlstm(SEQUENCE_LENGTH, X_train.shape[-1])
    train_and_evaluate(
        MODEL_NAME, model, X_train, y_train, X_val, y_val, X_test, meta_test,
        attention_model=attention_model,
    )


if __name__ == "__main__":
    main()
