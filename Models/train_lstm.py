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
By default the division one-hot input is included (results go to
results/with_division/lstm/). Add --no-division to reproduce the original
setup from the defence draft (results/lstm/).

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
    pip install tensorflow scikit-learn pandas numpy matplotlib
"""

from dl_common import build_lstm, run_model, parse_division_flag

MODEL_NAME = "lstm"


def main(use_division: bool = None):
    if use_division is None:
        use_division = parse_division_flag()
    run_model(MODEL_NAME, build_lstm, use_division=use_division)


if __name__ == "__main__":
    main()
