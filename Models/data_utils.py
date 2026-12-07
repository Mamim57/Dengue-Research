"""
Shared data-loading, feature-selection, and train/test-splitting
utilities for every model script in this folder (XGBoost now; LSTM,
GRU, CNN-LSTM, Attention-LSTM, Attention-ConvLSTM later). Keeping this
in one place means every model is trained on the exact same feature
definition and the exact same train/test boundary, which is required
for a fair comparison across models.

Reads: Datasets/Model_Ready_Dataset.csv (produced by
Merging Scripts/05_feature_engineering.py). Never writes to it.
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Datasets" / "Model_Ready_Dataset.csv"

TARGET_REGRESSION = "next_month_dengue_cases"
# Population-normalized alternative target (see 05_feature_engineering.py
# for why): removes the population-size effect that makes raw case
# counts hard to compare/predict fairly across divisions of very
# different size (e.g. Dhaka vs Sylhet).
TARGET_REGRESSION_INCIDENCE = "next_month_incidence_per_100k"
TARGET_CLASSIFICATION = "outbreak_next_month"

NUMERIC_FEATURES = [
    "dengue_cases", "temp_avg", "temp_min", "temp_max", "rainfall",
    "humidity", "wind_speed", "surface_pressure", "solar_radiation",
    "population_2022", "population_density_2022", "household_size_2022",
    "incidence_per_100k",
    "cases_lag_1", "cases_lag_2",
    "rainfall_lag_1", "rainfall_lag_2", "rainfall_lag_3",
    "humidity_lag_1", "humidity_lag_2",
    "temp_avg_lag_1", "temp_avg_lag_2",
    "cases_rolling_3_month", "rainfall_rolling_3_month", "humidity_rolling_3_month",
]
SEASONAL_FEATURES = ["month", "monsoon_season", "post_monsoon_season"]
CATEGORICAL_FEATURES = ["division"]

# Raw "year" is deliberately NOT a default feature. It only ever
# increases across the dataset, so a model could latch onto it as a
# spurious trend that breaks down on any year outside the training
# range. The seasonal columns above capture the genuinely recurring
# signal instead.


def load_model_ready(required_lag_columns=None) -> pd.DataFrame:
    """Load Model_Ready_Dataset.csv.

    required_lag_columns: optional list of lag/rolling column names a
    specific model depends on (e.g. a model using lag_2 needs those
    rows to be non-null). Rows where any of them is still NaN (a
    division's first couple of available months, before enough history
    exists) are dropped -- only for that model's run, the underlying
    file is untouched.
    """
    df = pd.read_csv(DATA_PATH)
    if required_lag_columns:
        df = df.dropna(subset=required_lag_columns).reset_index(drop=True)
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric + seasonal features, plus one-hot encoded division."""
    X = df[NUMERIC_FEATURES + SEASONAL_FEATURES].copy()
    division_dummies = pd.get_dummies(df["division"], prefix="division")
    X = pd.concat([X, division_dummies], axis=1)
    return X


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2):
    """Split by calendar period, never randomly -- every test row's
    calendar month is >= every training row's calendar month, so no
    future information leaks into training. Splitting is done on the
    set of unique (year, month) periods present, not on raw row count,
    so all 8 divisions' rows for a given month land on the same side."""
    df = df.copy()
    df["_period"] = df["year"] * 12 + df["month"]
    periods = sorted(df["_period"].unique())

    cutoff_idx = int(len(periods) * (1 - test_fraction))
    cutoff_idx = max(1, min(cutoff_idx, len(periods) - 1))
    cutoff_period = periods[cutoff_idx]

    train = df[df["_period"] < cutoff_period].drop(columns="_period").reset_index(drop=True)
    test = df[df["_period"] >= cutoff_period].drop(columns="_period").reset_index(drop=True)
    return train, test
