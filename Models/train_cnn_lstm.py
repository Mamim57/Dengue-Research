"""
Trains and evaluates the CNN-LSTM model: same sequence data, split, and
evaluation as train_lstm.py, but a Conv1D layer first extracts local
(short-term) temporal patterns before the LSTM layer learns the
longer-range dependency (Dataset Documentation section 14.4).

NOTE: This script is written to be run manually later, e.g.:
    python "train_cnn_lstm.py"
By default the division one-hot input is included (results go to
results/with_division/cnn_lstm/). Add --no-division to reproduce the original
setup from the defence draft (results/cnn_lstm/).

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from dl_common import build_cnn_lstm, run_model, parse_division_flag

MODEL_NAME = "cnn_lstm"


def main(use_division: bool = None):
    if use_division is None:
        use_division = parse_division_flag()
    run_model(MODEL_NAME, build_cnn_lstm, use_division=use_division)


if __name__ == "__main__":
    main()
