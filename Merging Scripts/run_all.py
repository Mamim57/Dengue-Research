"""
Runs the full merging pipeline in order:
    1. 01_clean_dengue.py        -> Datasets/dengue_daily_clean.csv
    2. 02_clean_weather.py       -> Datasets/weather_daily_clean.csv
    3. 03_merge_final.py         -> Datasets/final_combined_dataset.csv (daily)
    4. 04_build_monthly.py       -> Datasets/Final_Monthly_Dataset.csv (monthly)
    5. 05_feature_engineering.py -> Datasets/Monthly_Features_Full.csv,
                                     Datasets/Model_Ready_Dataset.csv (for models)

Run manually when ready:
    python "run_all.py"

Requires: pandas, openpyxl (pip install pandas openpyxl)

NOTE: This file has NOT been executed. Nothing runs until you run it
yourself.
"""

import importlib.util
from pathlib import Path

SCRIPTS = [
    "01_clean_dengue.py",
    "02_clean_weather.py",
    "03_merge_final.py",
    "04_build_monthly.py",
    "05_feature_engineering.py",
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
