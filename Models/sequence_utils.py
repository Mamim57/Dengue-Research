"""
Shared sequence-building utilities for the deep learning models (LSTM,
GRU, CNN-LSTM, Attention-LSTM, Attention-ConvLSTM). Turns the monthly
grid into (samples, timesteps, features) windows for Keras, built the
SAME way for every model so results stay comparable to each other and
to the XGBoost benchmark in train_xgboost.py.

Reads Datasets/Monthly_Features_Full.csv (the FULL calendar grid, not
Model_Ready_Dataset.csv) as the source. A sequence needs several
CONSECUTIVE calendar months of input, and only the full grid correctly
represents which months are truly calendar-adjacent vs separated by a
reporting gap (e.g. 2020-2021) -- Model_Ready_Dataset.csv has already
had such rows dropped, which would silently stitch together non-
adjacent months if used here.

Framing: for a window of SEQUENCE_LENGTH consecutive months ending
right before calendar month M, the target is simply month M's own
dengue_cases / incidence_per_100k (i.e. "the month right after the
window" -- there is no need for the pre-shifted next_month_* columns
used by the flat-row XGBoost model; the windowing itself IS the
next-month framing).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
FULL_GRID_PATH = BASE_DIR / "Datasets" / "Monthly_Features_Full.csv"

# Dataset Documentation section 14.6 mentions "the previous 6 or 12
# months" as input. 6 is used here -- with 12 months, far fewer 12-in-
# a-row gap-free windows would survive the 2020-2021 reporting gap,
# leaving too little data to train on.
SEQUENCE_LENGTH = 6

# Per-timestep input features. Deliberately just the raw monthly series
# (no pre-computed lag/rolling columns) -- the whole point of a
# sequence model is to let it learn that temporal structure itself,
# rather than being handed the same lags XGBoost used.
SEQUENCE_FEATURES = [
    "dengue_cases", "temp_avg", "temp_min", "temp_max", "rainfall",
    "humidity", "wind_speed", "surface_pressure", "solar_radiation",
    "incidence_per_100k", "monsoon_season", "post_monsoon_season",
]


def load_full_grid() -> pd.DataFrame:
    df = pd.read_csv(FULL_GRID_PATH)
    return df.sort_values(["division", "year", "month"]).reset_index(drop=True)


def build_sequences(df: pd.DataFrame, seq_len: int = SEQUENCE_LENGTH):
    """
    Slide a window of `seq_len` consecutive months over each division's
    calendar-complete series. A window is kept only if:
      - every one of the seq_len input months has all SEQUENCE_FEATURES
        present (no gap month inside the window), and
      - the target month (right after the window) has a usable
        dengue_cases / incidence_per_100k value.

    Returns:
      X    : (n_samples, seq_len, n_features) float array
      y    : (n_samples,) float array -- target month's incidence_per_100k
             (population-normalized, matching the slightly better of the
             two XGBoost regression variants)
      meta : DataFrame, one row per sample, with the target month's
             division/year/month/population_2022/actual case count --
             needed to convert incidence predictions back to case counts
             and to report metrics per division.
    """
    X_list, y_list, meta_rows = [], [], []

    for division, g in df.groupby("division"):
        g = g.sort_values(["year", "month"]).reset_index(drop=True)

        # Safety check: the full grid must have exactly one row per
        # calendar month with no skips (guaranteed by
        # 05_feature_engineering.py's build_full_grid()).
        period = g["year"] * 12 + g["month"]
        assert (period.diff().dropna() == 1).all(), (
            f"{division}: rows are not calendar-contiguous -- re-check "
            f"Merging Scripts/05_feature_engineering.py's build_full_grid()."
        )

        feature_values = g[SEQUENCE_FEATURES].to_numpy(dtype=float)
        incidence_values = g["incidence_per_100k"].to_numpy(dtype=float)
        cases_values = g["dengue_cases"].to_numpy(dtype=float)
        valid_feature_row = ~np.isnan(feature_values).any(axis=1)

        n = len(g)
        for start in range(0, n - seq_len):
            end = start + seq_len  # target row index: the month right after the window

            if not valid_feature_row[start:end].all():
                continue
            if np.isnan(incidence_values[end]) or np.isnan(cases_values[end]):
                continue

            X_list.append(feature_values[start:end])
            y_list.append(incidence_values[end])
            meta_rows.append({
                "division": division,
                "year": int(g.loc[end, "year"]),
                "month": int(g.loc[end, "month"]),
                "population_2022": float(g.loc[end, "population_2022"]),
                "actual_next_month_cases": float(cases_values[end]),
            })

    if not X_list:
        raise RuntimeError(
            "No valid sequences were built -- seq_len may be longer than "
            "any gap-free stretch of months in the data."
        )

    X = np.stack(X_list)
    y = np.array(y_list, dtype=float)
    meta = pd.DataFrame(meta_rows)
    return X, y, meta


def chronological_split_sequences(X: np.ndarray, y: np.ndarray, meta: pd.DataFrame,
                                   test_fraction: float = 0.2):
    """Split by the TARGET month's calendar period (never randomly), the
    same way data_utils.chronological_split does for the flat XGBoost
    table, so both approaches are evaluated on a comparable test window."""
    period = (meta["year"] * 12 + meta["month"]).to_numpy()
    order = np.argsort(period)
    X, y, meta = X[order], y[order], meta.iloc[order].reset_index(drop=True)
    period = period[order]

    unique_periods = sorted(set(period))
    cutoff_idx = int(len(unique_periods) * (1 - test_fraction))
    cutoff_idx = max(1, min(cutoff_idx, len(unique_periods) - 1))
    cutoff_period = unique_periods[cutoff_idx]

    train_mask = period < cutoff_period
    test_mask = ~train_mask

    return (
        X[train_mask], y[train_mask], meta[train_mask].reset_index(drop=True),
        X[test_mask], y[test_mask], meta[test_mask].reset_index(drop=True),
    )


def chronological_train_val_split(X: np.ndarray, y: np.ndarray, meta: pd.DataFrame,
                                   val_fraction: float = 0.15, return_meta: bool = False):
    """Carve a validation set out of the tail of the TRAINING period only
    (for early stopping) -- keeps the real test set completely untouched
    and still respects time order (no shuffling)."""
    period = (meta["year"] * 12 + meta["month"]).to_numpy()
    order = np.argsort(period)
    X, y, meta = X[order], y[order], meta.iloc[order].reset_index(drop=True)

    n_val = max(1, int(len(X) * val_fraction))
    n_train = len(X) - n_val
    if return_meta:
        return (X[:n_train], y[:n_train], X[n_train:], y[n_train:],
                meta.iloc[:n_train].reset_index(drop=True),
                meta.iloc[n_train:].reset_index(drop=True))
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def scale_sequences(X_train: np.ndarray, *other_arrays: np.ndarray):
    """Fit a StandardScaler per feature on TRAINING data only, then
    apply it to X_train and every array passed in `other_arrays` (e.g.
    validation and test sets). Reshapes to 2D for sklearn and back."""
    n_train, seq_len, n_features = X_train.shape
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, n_features))

    def _apply(X):
        n = X.shape[0]
        return scaler.transform(X.reshape(-1, n_features)).reshape(n, seq_len, n_features)

    scaled = [_apply(X_train)] + [_apply(X) for X in other_arrays]
    return (*scaled, scaler)


# --------------------------------------------------------------------
# Division input (added after the supervisor's review)
# --------------------------------------------------------------------
# Without this, a model only sees the 12 weather/dengue series and has
# to work out WHICH division a window belongs to indirectly -- surface
# pressure (Sylhet's is clearly lower than every other division's) is
# an easy proxy for that, which can make pressure look important for
# the wrong reason. Giving the division explicitly as a one-hot input
# removes that shortcut, so the remaining feature importance reflects
# the variables' own contribution.
#
# The one-hot block is appended AFTER the 12 standardized features, is
# NOT standardized itself (it is already 0/1), and is repeated at every
# timestep of the window (the division does not change within a window).
DIVISIONS = ["Barishal", "Chattogram", "Dhaka", "Khulna",
             "Mymensingh", "Rajshahi", "Rangpur", "Sylhet"]
DIVISION_FEATURES = [f"division_{d}" for d in DIVISIONS]


def division_onehot(divisions, seq_len: int = SEQUENCE_LENGTH) -> np.ndarray:
    """(n, seq_len, len(DIVISIONS)) one-hot block for a list of division names."""
    divisions = list(divisions)
    oh = np.zeros((len(divisions), seq_len, len(DIVISIONS)), dtype=float)
    for i, d in enumerate(divisions):
        if d not in DIVISIONS:
            raise ValueError(f"Unknown division {d!r}; expected one of {DIVISIONS}")
        oh[i, :, DIVISIONS.index(d)] = 1.0
    return oh


def add_division_onehot(X: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    """Append the division one-hot block to already-scaled sequences."""
    if len(X) != len(meta):
        raise ValueError("X and meta must have the same number of rows")
    return np.concatenate([X, division_onehot(meta["division"], X.shape[1])], axis=2)


def prepare_dl_data(use_division: bool = True, seq_len: int = SEQUENCE_LENGTH):
    """Builds the exact train/val/test arrays every deep model uses:
    chronological 80/20 test split by target month, last 15% of the
    training period as validation, StandardScaler fitted on training
    data only (12 base features), then -- if use_division -- the
    unscaled division one-hot appended. Returns a dict."""
    df = load_full_grid()
    X, y, meta = build_sequences(df, seq_len=seq_len)

    X_train_full, y_train_full, meta_train_full, X_test, y_test, meta_test =         chronological_split_sequences(X, y, meta, test_fraction=0.2)
    X_train, y_train, X_val, y_val, meta_train, meta_val = chronological_train_val_split(
        X_train_full, y_train_full, meta_train_full, val_fraction=0.15, return_meta=True
    )
    X_train, X_val, X_test, scaler = scale_sequences(X_train, X_val, X_test)

    if use_division:
        X_train = add_division_onehot(X_train, meta_train)
        X_val = add_division_onehot(X_val, meta_val)
        X_test = add_division_onehot(X_test, meta_test)

    feature_names = SEQUENCE_FEATURES + (DIVISION_FEATURES if use_division else [])
    return {
        "X_train": X_train, "y_train": y_train, "meta_train": meta_train,
        "X_val": X_val, "y_val": y_val, "meta_val": meta_val,
        "X_test": X_test, "y_test": y_test, "meta_test": meta_test,
        "scaler": scaler, "feature_names": feature_names,
        "use_division": use_division,
    }
