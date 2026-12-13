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
By default the division one-hot input is included (results go to
results/with_division/attention_lstm/). Add --no-division to reproduce the original
setup from the defence draft (results/attention_lstm/).

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from dl_common import build_attention_lstm, run_model, parse_division_flag

MODEL_NAME = "attention_lstm"


def main(use_division: bool = None):
    if use_division is None:
        use_division = parse_division_flag()
    run_model(MODEL_NAME, build_attention_lstm, use_division=use_division)


if __name__ == "__main__":
    main()
