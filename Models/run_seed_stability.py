"""
Seed-stability test for ALL five deep learning models (answers "why
were only GRU and Attention-ConvLSTM tested with multiple seeds?").

Every model is trained with the same 5 fixed seeds (1, 7, 42, 123, 2024)
on exactly the same data/split/settings as its train_<model>.py script,
once WITHOUT the division input (the original setup in the defence
draft) and once WITH it. Only the random weight initialisation differs
between the runs of one model, so the spread of test R2 shows how much
of a model's score is seed luck.

A run is flagged "failed" if its test R2 is below 0.5 (the collapsed
Attention-ConvLSTM runs stop after ~20 epochs with R2 ~0.3).

Outputs (Models/results/seed_stability/):
    seed_stability_runs.csv     one row per (setup, model, seed)
    seed_stability_summary.csv  mean / std / min / max R2, MAE, RMSE per model,
                                plus the 5-seed ENSEMBLE (mean forecast) metrics
                                of every model -- so the final-model choice is
                                made between equally treated candidates
    seed_stability_predictions.csv  every run's forecasts (case counts) on the
                                validation and test sets

Model selection rule: the final model is chosen on the VALIDATION set
(val_ensemble_RMSE), never on the test set -- with division input, GRU
and LSTM are within ~0.005 test R2 of each other, and the validation set
is what separates them.

Run (takes a while: 50 trainings):
    python run_seed_stability.py
    python run_seed_stability.py --only-division     (25 trainings)
"""

import sys
import numpy as np
import pandas as pd
import tensorflow as tf

from sequence_utils import prepare_dl_data, SEQUENCE_LENGTH
from dl_common import (
    build_lstm, build_gru, build_cnn_lstm, build_attention_lstm, build_attention_convlstm,
    fit_model, predict_cases, case_metrics, RESULTS_BASE_DIR,
)

SEEDS = [1, 7, 42, 123, 2024]
FAIL_R2 = 0.5
MODELS = {
    "LSTM": build_lstm,
    "GRU": build_gru,
    "CNN-LSTM": build_cnn_lstm,
    "Attention-LSTM": build_attention_lstm,
    "Attention-ConvLSTM": build_attention_convlstm,
}
OUT_DIR = RESULTS_BASE_DIR / "seed_stability"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setups = [True] if "--only-division" in sys.argv[1:] else [False, True]
    rows, pred_rows = [], []
    for use_division in setups:
        data = prepare_dl_data(use_division=use_division)
        actual = data["meta_test"]["actual_next_month_cases"].to_numpy()
        setup = "with division" if use_division else "without division (original)"
        for name, builder in MODELS.items():
            for seed in SEEDS:
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model, _ = builder(SEQUENCE_LENGTH, data["X_train"].shape[-1])
                hist = fit_model(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"])
                pred = predict_cases(model, data["X_test"], data["meta_test"])
                m = case_metrics(actual, pred)
                for split in ("val", "test"):
                    md = data[f"meta_{split}"]
                    pr = md[["division", "year", "month", "actual_next_month_cases"]].copy()
                    pr["predicted_cases"] = pred if split == "test" else predict_cases(model, data["X_val"], md)
                    pr["split"], pr["setup"], pr["model"], pr["seed"] = split, setup, name, seed
                    pred_rows.append(pr)
                m.update(setup=setup, model=name, seed=seed, epochs_trained=len(hist.history["loss"]))
                rows.append(m)
                print(f"{setup:28s} {name:20s} seed {seed:>4}: R2={m['R2']:.3f} "
                      f"MAE={m['MAE']:.0f} RMSE={m['RMSE']:.0f} epochs={m['epochs_trained']}", flush=True)
                # save progressively so a crash midway keeps finished runs
                pd.DataFrame(rows)[["setup", "model", "seed", "MAE", "RMSE", "MAPE", "R2",
                                    "epochs_trained"]].to_csv(OUT_DIR / "seed_stability_runs.csv", index=False)

    runs = pd.DataFrame(rows)
    preds = pd.concat(pred_rows, ignore_index=True)
    preds.to_csv(OUT_DIR / "seed_stability_predictions.csv", index=False)
    summary = runs.groupby(["setup", "model"], sort=False).agg(
        R2_mean=("R2", "mean"), R2_std=("R2", lambda s: s.std(ddof=0)),
        R2_min=("R2", "min"), R2_max=("R2", "max"),
        MAE_mean=("MAE", "mean"), RMSE_mean=("RMSE", "mean"),
        failed_runs=("R2", lambda s: int((s < FAIL_R2).sum())),
    ).reset_index()

    ens_rows = []
    keys = ["division", "year", "month"]
    for (setup, name), g in preds.groupby(["setup", "model"], sort=False):
        row = {"setup": setup, "model": name}
        for split, prefix in (("val", "val_ensemble_"), ("test", "ensemble_")):
            gs = g[g["split"] == split]
            e = gs.groupby(keys, sort=False).agg(actual=("actual_next_month_cases", "first"),
                                                 pred=("predicted_cases", "mean")).reset_index()
            em = case_metrics(e["actual"].to_numpy(), e["pred"].to_numpy())
            row.update({f"{prefix}MAE": em["MAE"], f"{prefix}RMSE": em["RMSE"], f"{prefix}R2": em["R2"]})
            if split == "test":
                row["ensemble_mean_signed_error"] = float((e["pred"] - e["actual"]).mean())
        ens_rows.append(row)
    summary = summary.merge(pd.DataFrame(ens_rows), on=["setup", "model"])
    summary.to_csv(OUT_DIR / "seed_stability_summary.csv", index=False)
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
