"""
Final model: 5-seed ensemble of the GRU with the division one-hot input.

Why an ensemble: a single GRU's test R2 moves by a few points depending
only on the random weight initialisation (see run_seed_stability.py).
Training the SAME architecture with 5 fixed seeds and averaging their
case-count forecasts removes most of that seed luck, so the reported
result no longer depends on which seed happened to be chosen.

Everything else is identical to train_gru.py: same sequences, same
chronological split, same scaler (fitted on training data only), same
log1p target, same early stopping. Seeds are fixed in advance
(1, 7, 42, 123, 2024 -- the same seeds as the stability test) and the
test set is used only for the final evaluation.

Outputs (Models/results/with_division/gru_ensemble/):
    seed_<s>.keras            one trained GRU per seed (used by the app)
    scaler.joblib             StandardScaler for the 12 base features
    ensemble_config.json      seeds, feature order, division order
    metrics.json              ensemble test metrics (case counts)
    per_seed_metrics.csv      each single seed's test metrics
    predictions.csv           actual vs ensemble (+ each seed) forecasts
    metrics_by_division.csv   ensemble MAE/RMSE per division

Run:
    python train_gru_ensemble.py
"""

import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error

from sequence_utils import prepare_dl_data, SEQUENCE_LENGTH, SEQUENCE_FEATURES, DIVISIONS
from dl_common import build_gru, fit_model, predict_cases, case_metrics, RESULTS_BASE_DIR

SEEDS = [1, 7, 42, 123, 2024]
OUT_DIR = RESULTS_BASE_DIR / "with_division" / "gru_ensemble"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_dl_data(use_division=True)
    meta_test = data["meta_test"]
    actual = meta_test["actual_next_month_cases"].to_numpy()
    joblib.dump(data["scaler"], OUT_DIR / "scaler.joblib")

    preds, rows = {}, []
    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        model, _ = build_gru(SEQUENCE_LENGTH, data["X_train"].shape[-1])
        hist = fit_model(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"])
        model.save(OUT_DIR / f"seed_{seed}.keras")
        p = predict_cases(model, data["X_test"], meta_test)
        preds[seed] = p
        m = case_metrics(actual, p)
        m.update(seed=seed, epochs_trained=len(hist.history["loss"]))
        rows.append(m)
        print(f"seed {seed:>4}: R2={m['R2']:.3f} MAE={m['MAE']:.0f} RMSE={m['RMSE']:.0f} "
              f"epochs={m['epochs_trained']}", flush=True)

    per_seed = pd.DataFrame(rows)[["seed", "MAE", "RMSE", "MAPE", "R2", "epochs_trained"]]
    per_seed.to_csv(OUT_DIR / "per_seed_metrics.csv", index=False)

    ens = np.mean([preds[s] for s in SEEDS], axis=0)
    metrics = case_metrics(actual, ens)
    metrics.update({
        "mean_signed_error": float(np.mean(ens - actual)),
        "single_seed_R2_mean": float(per_seed["R2"].mean()),
        "single_seed_R2_std": float(per_seed["R2"].std(ddof=0)),
        "single_seed_R2_min": float(per_seed["R2"].min()),
        "single_seed_R2_max": float(per_seed["R2"].max()),
        "n_train": int(len(data["X_train"])),
        "n_val": int(len(data["X_val"])),
        "n_test": int(len(data["X_test"])),
        "seeds": SEEDS,
    })
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(OUT_DIR / "ensemble_config.json", "w") as f:
        json.dump({
            "seeds": SEEDS,
            "model_files": [f"seed_{s}.keras" for s in SEEDS],
            "sequence_length": SEQUENCE_LENGTH,
            "base_features": SEQUENCE_FEATURES,
            "divisions": DIVISIONS,
            "combine": "mean of per-seed case-count forecasts",
            "target": "log1p(incidence_per_100k) of the month after the window",
        }, f, indent=2)

    out = meta_test[["division", "year", "month"]].copy()
    out["actual_next_month_cases"] = actual
    out["predicted_next_month_cases"] = ens
    for s in SEEDS:
        out[f"pred_seed_{s}"] = preds[s]
    out.to_csv(OUT_DIR / "predictions.csv", index=False)

    per_div = out.groupby("division").apply(lambda d: pd.Series({
        "MAE": mean_absolute_error(d["actual_next_month_cases"], d["predicted_next_month_cases"]),
        "RMSE": np.sqrt(mean_squared_error(d["actual_next_month_cases"], d["predicted_next_month_cases"])),
        "n": len(d),
    }), include_groups=False).reset_index()
    per_div.to_csv(OUT_DIR / "metrics_by_division.csv", index=False)

    print("\nENSEMBLE:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in metrics.items()})
    print(per_div.to_string(index=False))
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
