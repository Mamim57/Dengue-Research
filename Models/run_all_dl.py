"""
Runs all 5 deep learning model scripts in order, then the final
comparison against XGBoost:
    1. train_lstm.py
    2. train_gru.py
    3. train_cnn_lstm.py
    4. train_attention_lstm.py
    5. train_attention_convlstm.py
    6. train_gru_ensemble.py   (final model: 5-seed GRU + division)
    7. compare_all_models.py

By default the deep models get the division one-hot input (results in
results/with_division/). `python run_all_dl.py --no-division` re-runs the
original setup of the defence draft instead (results/<model>/) and skips
the ensemble.

Run manually when ready (train_xgboost.py should already have been run
at least once so compare_all_models.py has something to compare against):
    python "run_all_dl.py"

Each deep learning model can take a few minutes to train.
"""

import importlib.util
from pathlib import Path

SCRIPTS = [
    "train_lstm.py",
    "train_gru.py",
    "train_cnn_lstm.py",
    "train_attention_lstm.py",
    "train_attention_convlstm.py",
    "train_gru_ensemble.py",
    "compare_all_models.py",
]


def run_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


def main():
    import sys
    here = Path(__file__).resolve().parent
    no_div = "--no-division" in sys.argv[1:]
    for name in SCRIPTS:
        if no_div and name == "train_gru_ensemble.py":
            continue
        print(f"\n=== Running {name} ===")
        run_script(here / name)


if __name__ == "__main__":
    main()
