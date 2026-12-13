"""
Trains and evaluates the GRU model: same sequence data, split, and
evaluation as train_lstm.py, but with a GRU recurrent layer instead of
LSTM (simpler gating, often competitive on small datasets -- Dataset
Documentation section 14.3).

NOTE: This script is written to be run manually later, e.g.:
    python "train_gru.py"
By default the division one-hot input is included (results go to
results/with_division/gru/). Add --no-division to reproduce the original
setup from the defence draft (results/gru/).

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from dl_common import build_gru, run_model, parse_division_flag

MODEL_NAME = "gru"


def main(use_division: bool = None):
    if use_division is None:
        use_division = parse_division_flag()
    run_model(MODEL_NAME, build_gru, use_division=use_division, save_scaler=True)


if __name__ == "__main__":
    main()
