"""
Shared Keras model-building and train/evaluate/explain code for every
deep learning model in this folder (LSTM, GRU, CNN-LSTM, Attention-LSTM,
Attention-ConvLSTM). Keeping this in one place means all five models
are trained with the same optimizer/early-stopping settings and
evaluated with the exact same metrics, on data built the same way
(sequence_utils.py) -- the only thing that differs between the five
train_*.py scripts is the model architecture itself.

Target: each model predicts the target month's incidence_per_100k
(population-normalized), which is converted back to case counts
(cases = incidence / 100000 * population_2022) for reporting, matching
the slightly-better of the two XGBoost regression variants
(train_xgboost.py) so all six models are compared in the same units.

Note on "Attention-ConvLSTM": the original ConvLSTM architecture is
built for spatial-temporal GRID data (e.g. video frames), which does
not apply here -- each division is a single time series of feature
vectors, not a spatial grid. Following common practice in time-series
forecasting literature, "ConvLSTM" is implemented here as a Conv1D
temporal-pattern extractor feeding into an LSTM (i.e. Conv1D+LSTM),
which is what distinguishes it from CNN-LSTM (same idea, no attention)
and from Attention-LSTM (attention, no Conv1D stage).

Requires: tensorflow, scikit-learn, matplotlib, pandas, numpy
    pip install tensorflow scikit-learn matplotlib pandas numpy
"""

import json
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf

RESULTS_BASE_DIR = Path(__file__).resolve().parent / "results"

# Fixed seed so re-running a script gives the same result every time --
# with only a few hundred training sequences, an unseeded run's weight
# initialization alone can swing R2 by a large margin (this is exactly
# why the first run showed GRU at 0.93 and LSTM, an almost identical
# architecture, at 0.80 -- that gap was random-seed luck, not a real
# architectural difference). This does not by itself prove a model is
# good, only that its score will stop changing between runs; comparing
# several different SEED values is the real way to check how stable a
# model's result is.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# --------------------------------------------------------------------
# Custom attention layer (shared by Attention-LSTM and Attention-ConvLSTM)
# --------------------------------------------------------------------
class AttentionPooling(tf.keras.layers.Layer):
    """Additive attention over the time axis: learns a scalar importance
    score for each of the seq_len input months, softmax-normalizes them,
    and returns both the attention-weighted context vector (fed onward
    to the output Dense layer) and the raw per-timestep weights (used
    afterwards for the XAI explanation of "which past months mattered
    most")."""

    def __init__(self, units: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dense1 = tf.keras.layers.Dense(units, activation="tanh")
        self.dense2 = tf.keras.layers.Dense(1)

    def call(self, inputs):
        # inputs: (batch, timesteps, features)
        score = self.dense2(self.dense1(inputs))            # (batch, timesteps, 1)
        weights = tf.nn.softmax(score, axis=1)               # (batch, timesteps, 1)
        context = tf.reduce_sum(weights * inputs, axis=1)    # (batch, features)
        return context, weights

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


# --------------------------------------------------------------------
# Model builders -- each returns (model, attention_model_or_None)
# --------------------------------------------------------------------
def build_lstm(seq_len: int, n_features: int):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, n_features)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ], name="lstm")
    return model, None


def build_gru(seq_len: int, n_features: int):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, n_features)),
        tf.keras.layers.GRU(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ], name="gru")
    return model, None


def build_cnn_lstm(seq_len: int, n_features: int):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, n_features)),
        tf.keras.layers.Conv1D(filters=16, kernel_size=3, padding="causal", activation="relu"),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ], name="cnn_lstm")
    return model, None


def build_attention_lstm(seq_len: int, n_features: int):
    inputs = tf.keras.Input(shape=(seq_len, n_features))
    lstm_out = tf.keras.layers.LSTM(32, return_sequences=True)(inputs)
    lstm_out = tf.keras.layers.Dropout(0.2)(lstm_out)
    context, attn_weights = AttentionPooling(16)(lstm_out)
    x = tf.keras.layers.Dense(16, activation="relu")(context)
    output = tf.keras.layers.Dense(1)(x)

    model = tf.keras.Model(inputs=inputs, outputs=output, name="attention_lstm")
    attention_model = tf.keras.Model(inputs=inputs, outputs=attn_weights, name="attention_lstm_weights")
    return model, attention_model


def build_attention_convlstm(seq_len: int, n_features: int):
    inputs = tf.keras.Input(shape=(seq_len, n_features))
    x = tf.keras.layers.Conv1D(filters=16, kernel_size=3, padding="causal", activation="relu")(inputs)
    lstm_out = tf.keras.layers.LSTM(32, return_sequences=True)(x)
    lstm_out = tf.keras.layers.Dropout(0.2)(lstm_out)
    context, attn_weights = AttentionPooling(16)(lstm_out)
    dense = tf.keras.layers.Dense(16, activation="relu")(context)
    output = tf.keras.layers.Dense(1)(dense)

    model = tf.keras.Model(inputs=inputs, outputs=output, name="attention_convlstm")
    attention_model = tf.keras.Model(inputs=inputs, outputs=attn_weights, name="attention_convlstm_weights")
    return model, attention_model


# --------------------------------------------------------------------
# Shared metric + train/evaluate/explain pipeline
# --------------------------------------------------------------------
def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def fit_model(model, X_train, y_train, X_val, y_val,
              epochs: int = 200, batch_size: int = 16, patience: int = 15):
    """Compile + fit on log1p(incidence) with the shared settings (Adam
    with clipnorm=1.0, MSE, early stopping on val_loss restoring the
    best weights). Returns the Keras History."""
    model.compile(optimizer=tf.keras.optimizers.Adam(clipnorm=1.0), loss="mse", metrics=["mae"])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )
    return model.fit(
        X_train, np.log1p(y_train),
        validation_data=(X_val, np.log1p(y_val)),
        epochs=epochs, batch_size=batch_size, callbacks=[early_stop], verbose=0,
    )


def predict_cases(model, X: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    """Model output (log1p incidence) -> case counts, clipped at 0."""
    pred_log = model.predict(X, verbose=0).reshape(-1)
    pred_incidence = np.clip(np.expm1(pred_log), a_min=0, a_max=None)
    return pred_incidence / 100000 * meta["population_2022"].to_numpy()


def case_metrics(actual_cases, pred_cases) -> dict:
    return {
        "MAE": float(mean_absolute_error(actual_cases, pred_cases)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_cases, pred_cases))),
        "MAPE": mape(actual_cases, pred_cases),
        "R2": float(r2_score(actual_cases, pred_cases)),
    }


def results_dir_for(model_name: str, use_division: bool) -> Path:
    """Original (no-division) results stay in results/<model>/ exactly as
    reported in the defence draft; division-input results go to
    results/with_division/<model>/ so both versions sit side by side."""
    if use_division:
        return RESULTS_BASE_DIR / "with_division" / model_name
    return RESULTS_BASE_DIR / model_name


def run_model(model_name: str, builder, use_division: bool = True, seed: int = SEED,
              save_scaler: bool = False):
    """Shared main() body for every train_<model>.py script."""
    import joblib
    from sequence_utils import prepare_dl_data, SEQUENCE_LENGTH

    data = prepare_dl_data(use_division=use_division)
    results_dir = results_dir_for(model_name, use_division)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{model_name}] division input: {use_division}  ->  {results_dir}")
    print(f"Train: {len(data['X_train'])}  Val: {len(data['X_val'])}  Test: {len(data['X_test'])}  "
          f"features per timestep: {data['X_train'].shape[-1]}")
    if save_scaler:
        joblib.dump(data["scaler"], results_dir / "scaler.joblib")

    tf.keras.utils.set_random_seed(seed)
    model, attention_model = builder(SEQUENCE_LENGTH, data["X_train"].shape[-1])
    return train_and_evaluate(
        model_name, model, data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        data["X_test"], data["meta_test"], attention_model=attention_model,
        results_dir=results_dir,
    )


def parse_division_flag() -> bool:
    """`python train_x.py` -> with division (default);
    `python train_x.py --no-division` -> original setup from the draft."""
    import sys
    return "--no-division" not in sys.argv[1:]


def train_and_evaluate(
    model_name: str,
    model: tf.keras.Model,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, meta_test: pd.DataFrame,
    attention_model: tf.keras.Model = None,
    epochs: int = 200,
    batch_size: int = 16,
    patience: int = 15,
    results_dir: Path = None,
):
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_BASE_DIR / model_name
    results_dir.mkdir(parents=True, exist_ok=True)

    # Same fix applied to the XGBoost regression models: incidence_per_100k
    # is right-skewed (a handful of outbreak months, mostly low values
    # otherwise). Training directly on raw incidence let a few extreme
    # points dominate the MSE loss and, for the more complex Conv1D-based
    # models especially, pushed training into an unstable/overfit
    # regime (the 800-950% MAPE seen on the first run). Training on
    # log1p(incidence) instead compresses that skew; predictions are
    # converted back with expm1 before any metric or case-count
    # conversion happens.
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    # clipnorm caps how large a single gradient update can be -- cheap
    # extra stability for the deeper Conv1D-based models on this small
    # a dataset, on top of the log-target fix above.
    optimizer = tf.keras.optimizers.Adam(clipnorm=1.0)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train_log,
        validation_data=(X_val, y_val_log),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )

    # Save the trained model so a separate script (e.g. explain_gru.py)
    # can load it later for post-hoc explainability without needing to
    # retrain it (retraining would use a different random init unless
    # run in an identical fresh process, which isn't guaranteed).
    model.save(results_dir / "model.keras")

    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("MSE (log1p(incidence_per_100k) scale)")
    plt.legend()
    plt.title(f"{model_name} training curve")
    plt.tight_layout()
    plt.savefig(results_dir / "training_curve.png", dpi=150)
    plt.close()

    pred_log = model.predict(X_test, verbose=0).reshape(-1)
    pred_incidence = np.clip(np.expm1(pred_log), a_min=0, a_max=None)
    population = meta_test["population_2022"].to_numpy()
    pred_cases = pred_incidence / 100000 * population
    actual_cases = meta_test["actual_next_month_cases"].to_numpy()

    metrics = {
        "MAE": float(mean_absolute_error(actual_cases, pred_cases)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_cases, pred_cases))),
        "MAPE": mape(actual_cases, pred_cases),
        "R2": float(r2_score(actual_cases, pred_cases)),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "epochs_trained": len(history.history["loss"]),
    }
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{model_name}] metrics:", metrics)

    out = meta_test[["division", "year", "month"]].copy()
    out["actual_next_month_cases"] = actual_cases
    out["predicted_next_month_cases"] = pred_cases
    out.to_csv(results_dir / "predictions.csv", index=False)

    def _div_metrics(d: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "MAE": mean_absolute_error(d["actual_next_month_cases"], d["predicted_next_month_cases"]),
            "RMSE": np.sqrt(mean_squared_error(d["actual_next_month_cases"], d["predicted_next_month_cases"])),
            "n": len(d),
        })

    per_div = out.groupby("division")[["actual_next_month_cases", "predicted_next_month_cases"]].apply(_div_metrics).reset_index()
    per_div.to_csv(results_dir / "metrics_by_division.csv", index=False)
    print(f"[{model_name}] per-division error:")
    print(per_div.to_string(index=False))

    if attention_model is not None:
        # --- XAI: attention weights = which past months mattered most ---
        attn_weights = attention_model.predict(X_test, verbose=0)
        attn_weights = attn_weights.reshape(attn_weights.shape[0], attn_weights.shape[1])

        attn_df = meta_test[["division", "year", "month"]].copy()
        seq_len = attn_weights.shape[1]
        for t in range(seq_len):
            months_ago = seq_len - t  # column 0 = earliest month in the window
            attn_df[f"attn_months_ago_{months_ago}"] = attn_weights[:, t]
        attn_df.to_csv(results_dir / "attention_weights.csv", index=False)

        avg_weights = attn_weights.mean(axis=0)
        months_ago_labels = list(range(seq_len, 0, -1))
        plt.figure()
        plt.bar([str(m) for m in months_ago_labels], avg_weights)
        plt.xlabel("months before the predicted month")
        plt.ylabel("average attention weight")
        plt.title(f"{model_name}: which past months matter most (XAI)")
        plt.tight_layout()
        plt.savefig(results_dir / "attention_importance.png", dpi=150)
        plt.close()

    return model, metrics
