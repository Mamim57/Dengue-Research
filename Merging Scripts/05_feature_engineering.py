"""
Step 5 of the pipeline: turn the final monthly dataset into a feature-
engineered, model-ready dataset (lag, rolling, seasonal, and target
features).

Input : Datasets/Final_Monthly_Dataset.csv (from 04_build_monthly.py)
         -- read-only, NEVER modified by this script.
Outputs:
  Datasets/Monthly_Features_Full.csv
      Every division x every calendar month in range (a complete grid,
      including months with no dengue report at all), with all lag /
      rolling / seasonal / target columns added. Kept for
      transparency/audit -- still has NaNs where data was missing.
  Datasets/Model_Ready_Dataset.csv
      Same as above, but rows unsuitable for training are dropped:
        - current month's dengue_cases missing
        - current month's weather missing
        - target (next_month_dengue_cases) missing (last month of each
          division's series, or a gap right after it)
      Lag/rolling columns may still be NaN for a division's first few
      available months -- left in place since different models use
      different lag depths; drop further NaNs per-model as needed.

Why a full calendar grid first (important):
  Dengue reporting has real gaps (e.g. 2020-2021). If lag/rolling
  features were computed directly on the existing (gappy) rows, a
  "previous row" could actually be several calendar months earlier,
  silently mislabeling it as "last month". Building one row per
  division per calendar month FIRST (with NaN where there is no data),
  then using pandas .shift()/.rolling() on that continuous grid, makes
  shift(1) always mean "exactly one calendar month back" -- gaps
  correctly produce NaN instead of a wrong value.

NOTE: This script is written to be run manually later, e.g.:
    python "05_feature_engineering.py"
It has NOT been executed as part of writing it.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_XLSX = BASE_DIR / "Raw Datasets" / "Dengue Data" / "Dengue_Thesis_Raw_Data_2019_to_2026.xlsx"
DATA_DIR = BASE_DIR / "Datasets"

CANONICAL_DIVISIONS = [
    "Dhaka", "Chattogram", "Rajshahi", "Khulna",
    "Barishal", "Sylhet", "Rangpur", "Mymensingh",
]

MONSOON_MONTHS = {6, 7, 8, 9}
POST_MONSOON_MONTHS = {10, 11}

OUTBREAK_PERCENTILE = 0.75


def load_division_info() -> pd.DataFrame:
    raw = pd.read_excel(RAW_XLSX, sheet_name="4_Division_Info", header=None)
    header_row_idx = raw.index[raw[0] == "division"][0]
    df = pd.read_excel(RAW_XLSX, sheet_name="4_Division_Info", header=header_row_idx)
    return df[["division", "population_2022", "population_density_2022", "household_size_2022"]]


def build_full_grid(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per division per calendar month, from the dataset's
    earliest to latest year-month, with actual data left-joined on."""
    monthly = monthly.copy()
    dates = pd.to_datetime(
        dict(year=monthly["year"], month=monthly["month"], day=1)
    )
    monthly["period"] = dates.dt.to_period("M")

    full_range = pd.period_range(monthly["period"].min(), monthly["period"].max(), freq="M")
    grid = pd.MultiIndex.from_product(
        [CANONICAL_DIVISIONS, full_range], names=["division", "period"]
    ).to_frame(index=False)

    grid = grid.merge(monthly.drop(columns=["year", "month"]), on=["division", "period"], how="left")
    grid["year"] = grid["period"].dt.year
    grid["month"] = grid["period"].dt.month
    grid = grid.sort_values(["division", "period"]).reset_index(drop=True)
    return grid


def add_lag_features(grid: pd.DataFrame) -> pd.DataFrame:
    g = grid.groupby("division")
    grid["cases_lag_1"] = g["dengue_cases"].shift(1)
    grid["cases_lag_2"] = g["dengue_cases"].shift(2)
    grid["rainfall_lag_1"] = g["rainfall"].shift(1)
    grid["rainfall_lag_2"] = g["rainfall"].shift(2)
    grid["rainfall_lag_3"] = g["rainfall"].shift(3)
    grid["humidity_lag_1"] = g["humidity"].shift(1)
    grid["humidity_lag_2"] = g["humidity"].shift(2)
    grid["temp_avg_lag_1"] = g["temp_avg"].shift(1)
    grid["temp_avg_lag_2"] = g["temp_avg"].shift(2)
    return grid


def add_rolling_features(grid: pd.DataFrame) -> pd.DataFrame:
    # Trailing 3-month window INCLUDING the current month (matches the
    # Dataset Documentation example: the row for August carries
    # cases_rolling_3_month = mean of June+July+August, used together
    # with other August features to predict September).
    grid["cases_rolling_3_month"] = grid.groupby("division")["dengue_cases"].transform(
        lambda s: s.rolling(window=3, min_periods=3).mean()
    )
    grid["rainfall_rolling_3_month"] = grid.groupby("division")["rainfall"].transform(
        lambda s: s.rolling(window=3, min_periods=3).sum()
    )
    grid["humidity_rolling_3_month"] = grid.groupby("division")["humidity"].transform(
        lambda s: s.rolling(window=3, min_periods=3).mean()
    )
    return grid


def add_seasonal_features(grid: pd.DataFrame) -> pd.DataFrame:
    grid["monsoon_season"] = grid["month"].isin(MONSOON_MONTHS).astype(int)
    grid["post_monsoon_season"] = grid["month"].isin(POST_MONSOON_MONTHS).astype(int)
    return grid


def add_targets(grid: pd.DataFrame) -> pd.DataFrame:
    grid["next_month_dengue_cases"] = grid.groupby("division")["dengue_cases"].shift(-1)

    # Population-normalized alternative regression target. Raw
    # dengue_cases scales with a division's population (Dhaka's ~44M vs
    # Sylhet's ~11M), so a single pooled model trained on raw counts
    # naturally prioritizes getting big-population divisions right at
    # the expense of relative accuracy on smaller ones. Predicting
    # incidence_per_100k instead removes that population-size effect;
    # convert back with cases = incidence/100000 * population_2022 when
    # case counts are needed for reporting/interpretation.
    grid["next_month_incidence_per_100k"] = grid.groupby("division")["incidence_per_100k"].shift(-1)

    # Division-wise 75th percentile of historical monthly cases, used as
    # the outbreak threshold (Dataset Documentation section 13.2).
    # NOTE: computed here over the FULL available history for
    # convenience. For a rigorous train/test evaluation later, recompute
    # this threshold using TRAINING rows only, to avoid leaking
    # information about future months into the threshold.
    # DONE: Models/train_xgboost.py now recomputes this label from
    # training months only before training/evaluating the outbreak
    # classifier (THRESHOLD_MODE = "train_only"); the full-history column
    # below is kept in the dataset only for backward compatibility.
    thresholds = grid.groupby("division")["dengue_cases"].transform(
        lambda s: s.quantile(OUTBREAK_PERCENTILE)
    )
    grid["outbreak_next_month"] = (grid["next_month_dengue_cases"] > thresholds).astype("Int64")
    # Keep as missing where the next-month value itself is missing.
    grid.loc[grid["next_month_dengue_cases"].isna(), "outbreak_next_month"] = pd.NA
    return grid


def refill_static_division_columns(grid: pd.DataFrame, division_info: pd.DataFrame) -> pd.DataFrame:
    # Grid rows for calendar months with no source data also lack
    # population/density/household_size (they came from the join).
    # These are static per division, so re-merge them directly instead
    # of leaving grid gaps blank.
    grid = grid.drop(
        columns=["population_2022", "population_density_2022", "household_size_2022"]
    )
    grid = grid.merge(division_info, on="division", how="left")
    grid["incidence_per_100k"] = grid["dengue_cases"] / grid["population_2022"] * 100000
    return grid


FEATURE_COLUMN_ORDER = [
    "division", "year", "month",
    "dengue_cases", "temp_avg", "temp_min", "temp_max", "rainfall",
    "humidity", "wind_speed", "surface_pressure", "solar_radiation",
    "population_2022", "population_density_2022", "household_size_2022",
    "incidence_per_100k",
    "cases_lag_1", "cases_lag_2",
    "rainfall_lag_1", "rainfall_lag_2", "rainfall_lag_3",
    "humidity_lag_1", "humidity_lag_2",
    "temp_avg_lag_1", "temp_avg_lag_2",
    "cases_rolling_3_month", "rainfall_rolling_3_month", "humidity_rolling_3_month",
    "monsoon_season", "post_monsoon_season",
    "next_month_dengue_cases", "next_month_incidence_per_100k", "outbreak_next_month",
]


def main():
    monthly = pd.read_csv(DATA_DIR / "Final_Monthly_Dataset.csv")
    division_info = load_division_info()

    grid = build_full_grid(monthly)
    grid = refill_static_division_columns(grid, division_info)
    grid = add_lag_features(grid)
    grid = add_rolling_features(grid)
    grid = add_seasonal_features(grid)
    grid = add_targets(grid)

    grid = grid[FEATURE_COLUMN_ORDER]
    grid = grid.sort_values(["division", "year", "month"]).reset_index(drop=True)

    full_path = DATA_DIR / "Monthly_Features_Full.csv"
    grid.to_csv(full_path, index=False)
    print(f"Saved {len(grid)} rows (full calendar grid) -> {full_path}")

    # Model-ready filter: drop rows unusable for direct supervised
    # training. This is the ONLY place rows get dropped, and it never
    # touches Final_Monthly_Dataset.csv itself.
    ready = grid[
        grid["dengue_cases"].notna()
        & grid["temp_avg"].notna()
        & grid["next_month_dengue_cases"].notna()
    ].copy()

    ready_path = DATA_DIR / "Model_Ready_Dataset.csv"
    ready.to_csv(ready_path, index=False)
    print(f"Saved {len(ready)} rows (model-ready) -> {ready_path}")

    dropped = len(grid) - len(ready)
    print(
        f"Dropped {dropped} rows: missing current dengue_cases, missing "
        f"current weather, or missing next_month_dengue_cases target."
    )
    per_div = ready.groupby("division").size()
    print("Model-ready rows per division:")
    print(per_div)


if __name__ == "__main__":
    main()
