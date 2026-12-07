"""
Step 1 of the merging pipeline: clean the raw DGHS dengue sheet.

This keeps DAILY granularity (one row per original report entry) -- it
does NOT aggregate to monthly. That is a separate, later step.

Input : Raw Datasets/Dengue Data/Dengue_Thesis_Raw_Data_2019_to_2026.xlsx
         (sheet "3_Dengue_Daily_Raw")
Output: Datasets/dengue_daily_clean.csv
         columns -> date, year, month, division, daily_cases

Columns dropped on purpose (project decision): entry_by, daily_deaths,
source_file_or_link. The messy raw "report_date" is replaced by a clean
"date" column (typos fixed, consistent YYYY-MM-DD format) -- a day-level
date is kept because it is required to correctly sync each row with that
exact day's weather data, and to keep ~14,400+ rows meaningfully
distinct.

NOTE: This script is written to be run manually later, e.g.:
    python "01_clean_dengue.py"
It has NOT been executed as part of writing it.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_XLSX = BASE_DIR / "Raw Datasets" / "Dengue Data" / "Dengue_Thesis_Raw_Data_2019_to_2026.xlsx"
OUT_DIR = BASE_DIR / "Datasets"

CANONICAL_DIVISIONS = [
    "Dhaka", "Chattogram", "Rajshahi", "Khulna",
    "Barishal", "Sylhet", "Rangpur", "Mymensingh",
]


def load_raw() -> pd.DataFrame:
    return pd.read_excel(RAW_XLSX, sheet_name="3_Dengue_Daily_Raw")


def drop_blank_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(how="all").reset_index(drop=True)


def fix_known_date_typos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fixes 3 specific report_date entry mistakes found by manually
    inspecting the raw sheet (cross-checked against the year column and
    source_file_or_link before those columns get dropped). These are
    targeted, exact-match fixes -- they will not touch any other rows.
    """
    df = df.copy()
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    source = df["source_file_or_link"].astype(str)

    # Fix 1: year mistyped as 2205 instead of 2025 (2 dates, 16 rows total
    # across all 8 divisions).
    mask = df["report_date"].dt.year == 2205
    df.loc[mask, "report_date"] = df.loc[mask, "report_date"].apply(
        lambda d: d.replace(year=2025)
    )

    # Fix 2: a batch of rows dated 2023-03-24 is actually 2025-03-24 data
    # (the "year" column already correctly says 2025, and the source link
    # contains "20250324", not "20230324").
    mask = (df["report_date"] == pd.Timestamp("2023-03-24")) & source.str.contains(
        "20250324", na=False
    )
    df.loc[mask, "report_date"] = pd.Timestamp("2025-03-24")

    # Fix 3: a Dhaka row dated 2020-01-29 is actually 2020-01-30 data
    # (source link contains "20200130", not "20200129").
    mask = (
        (df["report_date"] == pd.Timestamp("2020-01-29"))
        & (df["division"].astype(str).str.strip() == "Dhaka")
        & source.str.contains("20200130", na=False)
    )
    df.loc[mask, "report_date"] = pd.Timestamp("2020-01-30")

    return df


def standardize_divisions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["division"] = df["division"].astype(str).str.strip()

    # Per Dataset Documentation section 2 / 10.2: if DGHS ever reports
    # "Dhaka City" and "Dhaka Division" as separate rows, they must be
    # combined into a single "Dhaka" during monthly aggregation later.
    # Renaming both to "Dhaka" here means that later step (summing by
    # division+year+month) will combine them automatically.
    # (Not observed in the current raw data; kept here defensively in
    # case a future data refresh reintroduces the split.)
    df["division"] = df["division"].replace(
        {"Dhaka City": "Dhaka", "Dhaka Division": "Dhaka"}
    )

    unknown = sorted(
        set(df["division"]) - set(CANONICAL_DIVISIONS) - {"None", "nan"}
    )
    if unknown:
        print(f"[WARNING] Unknown division name(s) found and excluded: {unknown}")

    return df[df["division"].isin(CANONICAL_DIVISIONS)]


def warn_on_residual_duplicates(df: pd.DataFrame) -> None:
    """
    Safety net: after the known fixes above, no (report_date, division)
    combination should repeat. If a future data update reintroduces a
    duplicate, this prints a warning so it doesn't silently create two
    rows for the same division+day.
    """
    dup_counts = df.groupby(["report_date", "division"]).size()
    dups = dup_counts[dup_counts > 1]
    if len(dups):
        print(
            f"[WARNING] {len(dups)} (report_date, division) combinations still "
            f"have more than one row after the known fixes -- please review:"
        )
        print(dups)


def recompute_year_month(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["report_date"].dt.year
    df["month"] = df["report_date"].dt.month
    return df


def main():
    OUT_DIR.mkdir(exist_ok=True)

    df = load_raw()
    df = drop_blank_rows(df)
    df = fix_known_date_typos(df)
    df = standardize_divisions(df)
    warn_on_residual_duplicates(df)
    df = recompute_year_month(df)

    df = df.rename(columns={"report_date": "date"})
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["daily_cases"] = pd.to_numeric(df["daily_cases"], errors="coerce")

    df = df[["date", "year", "month", "division", "daily_cases"]]
    df = df.sort_values(["division", "date"]).reset_index(drop=True)

    out_path = OUT_DIR / "dengue_daily_clean.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
