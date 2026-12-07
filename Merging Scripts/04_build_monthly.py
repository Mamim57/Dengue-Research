"""
Step 4 of the pipeline: aggregate the cleaned DAILY combined dataset into
the FINAL MONTHLY division-wise dataset used for modeling.

Input : Datasets/final_combined_dataset.csv  (from 03_merge_final.py,
         one row per division + day)
Output: Datasets/Final_Monthly_Dataset.csv
         columns -> division, year, month, dengue_cases,
                    temp_avg, temp_min, temp_max, rainfall, humidity,
                    wind_speed, surface_pressure, solar_radiation,
                    population_2022, population_density_2022,
                    household_size_2022, incidence_per_100k

Aggregation rules (per Dataset Documentation section 10.3 / thesis
report Table 4.3):
    dengue_cases                                    -> monthly SUM
    rainfall                                        -> monthly SUM
    temp_avg, temp_min, temp_max, humidity,
    wind_speed, surface_pressure, solar_radiation   -> monthly MEAN

A SUM only counts if at least one day in that division+month has a
value (min_count=1) -- if every day was blank, the month stays NaN
instead of silently becoming 0. "No report" is never treated as "zero
cases" or "zero rainfall".

daily_deaths is not included anywhere in this pipeline (dropped per
user instruction in 01_clean_dengue.py).

NOTE: This script is written to be run manually later, e.g.:
    python "04_build_monthly.py"
It has NOT been executed as part of writing it.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_XLSX = BASE_DIR / "Raw Datasets" / "Dengue Data" / "Dengue_Thesis_Raw_Data_2019_to_2026.xlsx"
DATA_DIR = BASE_DIR / "Datasets"

MEAN_VARS = [
    "temp_avg", "temp_min", "temp_max", "humidity",
    "wind_speed", "surface_pressure", "solar_radiation",
]
# Input daily file names the case column "daily_cases" (see
# 01_clean_dengue.py / 03_merge_final.py); it is renamed to
# "dengue_cases" for the monthly output below.
SUM_VARS = ["daily_cases", "rainfall"]

FINAL_COLUMN_ORDER = [
    "division", "year", "month", "dengue_cases",
    "temp_avg", "temp_min", "temp_max", "rainfall", "humidity",
    "wind_speed", "surface_pressure", "solar_radiation",
    "population_2022", "population_density_2022", "household_size_2022",
    "incidence_per_100k",
]


def load_division_info() -> pd.DataFrame:
    # Same approach as 03_merge_final.py: locate the header row by
    # finding the row whose first cell literally says "division".
    raw = pd.read_excel(RAW_XLSX, sheet_name="4_Division_Info", header=None)
    header_row_idx = raw.index[raw[0] == "division"][0]
    df = pd.read_excel(RAW_XLSX, sheet_name="4_Division_Info", header=header_row_idx)
    return df[["division", "population_2022", "population_density_2022", "household_size_2022"]]


def aggregate_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    agg_rules = {var: (lambda s: s.sum(min_count=1)) for var in SUM_VARS}
    agg_rules.update({var: "mean" for var in MEAN_VARS})

    monthly = daily.groupby(["division", "year", "month"], as_index=False).agg(agg_rules)
    monthly = monthly.rename(columns={"daily_cases": "dengue_cases"})
    return monthly


def main():
    daily = pd.read_csv(DATA_DIR / "final_combined_dataset.csv")
    division_info = load_division_info()

    monthly = aggregate_monthly(daily)
    monthly = monthly.merge(division_info, on="division", how="left")

    monthly["incidence_per_100k"] = (
        monthly["dengue_cases"] / monthly["population_2022"] * 100000
    )

    monthly = monthly[FINAL_COLUMN_ORDER]
    monthly = monthly.sort_values(["division", "year", "month"]).reset_index(drop=True)

    out_path = DATA_DIR / "Final_Monthly_Dataset.csv"
    monthly.to_csv(out_path, index=False)
    print(f"Saved {len(monthly)} rows -> {out_path}")

    missing_cases = monthly["dengue_cases"].isna().sum()
    print(
        f"Note: {missing_cases} division-months have no dengue_cases value "
        f"(every day that month was unreported/blank). Left as blank, not 0."
    )

    per_div = monthly.groupby("division")["dengue_cases"].apply(lambda s: s.notna().sum())
    print("Division-months with a dengue_cases value:")
    print(per_div)


if __name__ == "__main__":
    main()
