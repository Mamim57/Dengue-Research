"""
Step 2 of the merging pipeline: clean the 8 NASA POWER weather CSVs.

This keeps DAILY granularity (one row per calendar day per division) --
it does NOT aggregate to monthly. That is a separate, later step.

Input : Raw Datasets/Weather Data/weather_<division>_daily_2019_2026.csv
         (8 files, one per division)
Output: Datasets/weather_daily_clean.csv
         columns -> date, year, month, division, temp_avg, temp_min,
                    temp_max, rainfall, humidity, wind_speed,
                    surface_pressure, solar_radiation

Raw NASA codes are renamed to meaningful names right away -- they never
appear in the output:
    T2M_MAX -> temp_max        T2M_MIN -> temp_min
    T2M -> temp_avg            RH2M -> humidity
    PRECTOTCORR -> rainfall    PS -> surface_pressure
    WS2M -> wind_speed         ALLSKY_SFC_SW_DWN -> solar_radiation

NOTE: This script is written to be run manually later, e.g.:
    python "02_clean_weather.py"
It has NOT been executed as part of writing it.
"""

import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WEATHER_DIR = BASE_DIR / "Raw Datasets" / "Weather Data"
OUT_DIR = BASE_DIR / "Datasets"

# The weather filenames spell some divisions differently from the
# canonical spelling used in the dengue data / thesis (e.g. "chottogram"
# vs "Chattogram"). Map explicitly rather than guessing.
FILENAME_TO_DIVISION = {
    "barishal": "Barishal",
    "chottogram": "Chattogram",
    "dhaka": "Dhaka",
    "khulna": "Khulna",
    "mymensingh": "Mymensingh",
    "rajshahi": "Rajshahi",
    "rangpur": "Rangpur",
    "sylhet": "Sylhet",
}

RENAME_MAP = {
    "T2M_MAX": "temp_max",
    "T2M_MIN": "temp_min",
    "T2M": "temp_avg",
    "RH2M": "humidity",
    "PRECTOTCORR": "rainfall",
    "PS": "surface_pressure",
    "WS2M": "wind_speed",
    "ALLSKY_SFC_SW_DWN": "solar_radiation",
}

NASA_MISSING_VALUE = -999


def division_from_filename(path: Path) -> str:
    match = re.search(r"weather_([a-z]+)_daily", path.stem.lower())
    if not match:
        raise ValueError(f"Could not extract division name from file: {path.name}")
    key = match.group(1)
    if key not in FILENAME_TO_DIVISION:
        raise ValueError(f"Unknown division key '{key}' in file: {path.name}")
    return FILENAME_TO_DIVISION[key]


def find_header_row(path: Path) -> int:
    """NASA POWER CSVs start with ~15 lines of metadata before the real
    header row. Detect it instead of hardcoding a line number, so a
    slightly different header block length won't silently break this."""
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.startswith("YEAR,DOY"):
                return i
    raise ValueError(f"Could not find 'YEAR,DOY' header row in {path.name}")


def load_one_file(path: Path) -> pd.DataFrame:
    header_row = find_header_row(path)
    df = pd.read_csv(path, skiprows=header_row)

    # Drop rows where any weather variable is the NASA "missing" marker
    # (currently the last few days of each file, not yet available).
    value_cols = list(RENAME_MAP.keys())
    df = df[~(df[value_cols] == NASA_MISSING_VALUE).any(axis=1)]

    date = pd.to_datetime(df["YEAR"].astype(str), format="%Y") + pd.to_timedelta(
        df["DOY"].astype(int) - 1, unit="D"
    )
    df["date"] = date.dt.strftime("%Y-%m-%d")
    df["year"] = date.dt.year
    df["month"] = date.dt.month
    df["division"] = division_from_filename(path)

    df = df.rename(columns=RENAME_MAP)
    return df[["date", "year", "month", "division", *RENAME_MAP.values()]]


def main():
    OUT_DIR.mkdir(exist_ok=True)

    csv_files = sorted(WEATHER_DIR.glob("weather_*_daily_2019_2026.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No weather CSV files found in {WEATHER_DIR}")

    daily_frames = [load_one_file(p) for p in csv_files]
    daily = pd.concat(daily_frames, ignore_index=True)
    daily = daily.sort_values(["division", "date"]).reset_index(drop=True)

    out_path = OUT_DIR / "weather_daily_clean.csv"
    daily.to_csv(out_path, index=False)
    print(f"Saved {len(daily)} rows -> {out_path}")


if __name__ == "__main__":
    main()
