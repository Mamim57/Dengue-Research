"""
Runs all 5 deep learning model scripts in order, then the final
comparison against XGBoost:
    1. train_lstm.py
    2. train_gru.py
    3. train_cnn_lstm.py
    4. train_attention_lstm.py
    5. train_attention_convlstm.py
    6. compare_all_models.py

Run manually when ready (train_xgboost.py should already have been run
at least once so compare_all_models.py has something to compare against):
    python "run_all_dl.py"

NOTE: This file has NOT been executed. Nothing runs until you run it
yourself. Each deep learning model can take a few minutes to train.
"""

import importlib.util
from pathlib import Path

SCRIPTS = [
    "train_lstm.py",
    "train_gru.py",
    "train_cnn_lstm.py",
    "train_attention_lstm.py",
    "train_attention_convlstm.py",
    "compare_all_models.py",
]


def run_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


def main():
    here = Path(__file__).resolve().parent
    for name in SCRIPTS:
        print(f"\n=== Running {name} ===")
        run_script(here / name)


if __name__ == "__main__":
    main()
