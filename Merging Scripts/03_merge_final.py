"""
Step 3 of the merging pipeline: merge the cleaned DAILY dengue data with
the cleaned DAILY weather data and the static division demographic data
into one combined dataset.

Inputs : Datasets/dengue_daily_clean.csv    (from 01_clean_dengue.py)
         Datasets/weather_daily_clean.csv   (from 02_clean_weather.py)
         Raw Datasets/Dengue Data/Dengue_Thesis_Raw_Data_2019_to_2026.xlsx
             (sheet "4_Division_Info")
Output : Datasets/final_combined_dataset.csv

Join logic:
  - dengue_daily_clean is the BASE (LEFT side) of the join. Its rows
    define the final row count, so the output keeps the same ~14,400+
    rows as the cleaned raw dengue sheet -- this is NOT a monthly
    aggregation.
  - Because dengue reporting only starts 2019-08-27, and weather is only
    attached to dengue's existing rows (left join, not outer), weather
    data is automatically "synced" starting from that same date -- no
    weather-only rows appear for earlier dates.
  - Each dengue row is matched to weather on (division, date) so the
    exact same day's weather values are attached as extra columns.
  - population_2022 / population_density_2022 / household_size_2022 are
    static per division, so the same value repeats on every row that
    belongs to that division.

Not included here: incidence_per_100k. At daily granularity a per-day
"cases per 100k" figure is not very meaningful (case counts are small
and reporting is sporadic); it makes more sense once this file is later
aggregated to monthly totals, which is a separate future step.

NOTE: This script is written to be run manually later, e.g.:
    python "03_merge_final.py"
It has NOT been executed as part of writing it.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_XLSX = BASE_DIR / "Raw Datasets" / "Dengue Data" / "Dengue_Thesis_Raw_Data_2019_to_2026.xlsx"
DATA_DIR = BASE_DIR / "Datasets"

FINAL_COLUMN_ORDER = [
    "date", "year", "month", "division", "daily_cases",
    "temp_avg", "temp_min", "temp_max", "rainfall", "humidity",
    "wind_speed", "surface_pressure", "solar_radiation",
    "population_2022", "population_density_2022", "household_size_2022",
]


def load_division_info() -> pd.DataFrame:
    # The "4_Division_Info" sheet has a few descriptive text lines before
    # the real header row -- locate it by finding the row whose first
    # cell literally says "division", instead of hardcoding a row number.
    raw = pd.read_excel(RAW_XLSX, sheet_name="4_Division_Info", header=None)
    header_row_idx = raw.index[raw[0] == "division"][0]
    df = pd.read_excel(RAW_XLSX, sheet_name="4_Division_Info", header=header_row_idx)
    return df[["division", "population_2022", "population_density_2022", "household_size_2022"]]


def main():
    dengue = pd.read_csv(DATA_DIR / "dengue_daily_clean.csv")
    weather = pd.read_csv(DATA_DIR / "weather_daily_clean.csv")
    division_info = load_division_info()

    weather_vars = [
        "temp_avg", "temp_min", "temp_max", "rainfall", "humidity",
        "wind_speed", "surface_pressure", "solar_radiation",
    ]
    weather_slim = weather[["date", "division", *weather_vars]]

    merged = dengue.merge(weather_slim, on=["date", "division"], how="left")
    merged = merged.merge(division_info, on="division", how="left")

    merged = merged[FINAL_COLUMN_ORDER]
    merged = merged.sort_values(["division", "date"]).reset_index(drop=True)

    out_path = DATA_DIR / "final_combined_dataset.csv"
    merged.to_csv(out_path, index=False)
    print(f"Saved {len(merged)} rows -> {out_path}")

    missing_weather = merged["temp_avg"].isna().sum()
    print(
        f"Note: {missing_weather} dengue rows had no matching weather row "
        f"for that exact division+date (e.g. dates beyond NASA POWER's "
        f"available range). Their weather columns are left blank/NaN."
    )
    missing_cases = merged["daily_cases"].isna().sum()
    print(
        f"Note: {missing_cases} rows have a blank daily_cases (the DGHS "
        f"report existed for that date but did not include a case count "
        f"for that division). Left as blank, not 0."
    )


if __name__ == "__main__":
    main()
