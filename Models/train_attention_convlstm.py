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
By default the division one-hot input is included (results go to
results/with_division/attention_convlstm/). Add --no-division to reproduce the original
setup from the defence draft (results/attention_convlstm/).

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
"""

from dl_common import build_attention_convlstm, run_model, parse_division_flag

MODEL_NAME = "attention_convlstm"


def main(use_division: bool = None):
    if use_division is None:
        use_division = parse_division_flag()
    run_model(MODEL_NAME, build_attention_convlstm, use_division=use_division)


if __name__ == "__main__":
    main()
