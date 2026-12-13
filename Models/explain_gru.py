"""
Post-hoc explainability (XAI) for the final model: GRU.

GRU was picked as the model to carry forward because, unlike the other
6 candidates tested, it is BOTH the most accurate (R2 ~ 0.93,
Models/results/model_comparison.csv) AND verified stable across
repeated runs -- a 5-seed check showed R2 staying in [0.91, 0.95],
whereas Attention-ConvLSTM (the originally proposed "main model")
outright failed in 2 of those 5 seeds. See the conversation history /
work_plan.txt for that comparison.

GRU has no built-in attention mechanism, so its explanation here comes
from two POST-HOC PERMUTATION IMPORTANCE analyses -- model-agnostic,
need no extra library beyond what's already installed, and work on any
trained model regardless of architecture:

  1. Feature importance: for each of the 12 input variables (weather +
     dengue_cases + season flags), shuffle that variable's whole
     6-month sequence across test samples and measure how much worse
     the model's test RMSE gets. A bigger increase = the model relies
     on that variable more.

  2. "Which past month matters" importance: the same idea, but
     shuffling one whole calendar-month position (all variables at
     that timestep) instead of one variable -- directly comparable to
     the attention_importance.png plots already produced for
     Attention-LSTM / Attention-ConvLSTM, even though GRU itself has no
     attention layer.

A SHAP GradientExplainer run is also attempted as a bonus (visually
closer to the XGBoost SHAP plots) -- wrapped in try/except because
SHAP's deep-learning explainers are sensitive to the exact
shap/tensorflow version combination; if it fails, the two permutation
analyses above are unaffected and remain the primary XAI result.

Requires GRU to have been trained at least once with the CURRENT
dl_common.py (which now saves Models/results/gru/model.keras) --
re-run train_gru.py first if that file doesn't exist yet.

UPDATE (pre-defence review): the final model is now the 5-seed GRU
ensemble WITH the division one-hot input (train_gru_ensemble.py).
    python explain_gru.py             -> explains the final ensemble
        * the 8 division one-hot columns are shuffled TOGETHER as one
          grouped feature "division (one-hot)", so its importance is
          reported once, next to the 12 inputs
        * the timestep analysis shuffles only the 12 climate/dengue
          inputs of that month (the division stays attached to its row)
        * also writes feature_importance_per_seed.csv: the same analysis
          for each of the 5 GRUs separately, with the rank of every
          feature, to show which conclusions hold for every seed
        Outputs -> results/with_division/gru_ensemble/
    python explain_gru.py --original  -> the original analysis of the
        single GRU without division (results/gru/), as in the draft

Requires: tensorflow, scikit-learn, pandas, numpy, matplotlib
    (shap is optional -- only used for the bonus plot)
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_squared_error

from sequence_utils import (
    load_full_grid, build_sequences, chronological_split_sequences,
    chronological_train_val_split, scale_sequences, SEQUENCE_LENGTH,
    SEQUENCE_FEATURES,
)

ORIGINAL_DIR = Path(__file__).resolve().parent / "results" / "gru"
ENSEMBLE_DIR = Path(__file__).resolve().parent / "results" / "with_division" / "gru_ensemble"
RESULTS_DIR = ORIGINAL_DIR
MODEL_PATH = ORIGINAL_DIR / "model.keras"
DIVISION_GROUP = "division (one-hot)"

N_REPEATS = 20  # repeated random shuffles per feature/timestep, averaged
                # to reduce noise from any single unlucky/lucky shuffle
RNG = np.random.default_rng(42)


def rebuild_test_data():
    """Rebuilds the exact same train/val/test split and scaler as
    train_gru.py. This part is fully deterministic (chronological
    split + StandardScaler fit -- no randomness involved anywhere in
    it), so it reproduces the same X_test/meta_test the saved model was
    evaluated on, without needing to retrain anything."""
    df = load_full_grid()
    X, y, meta = build_sequences(df, seq_len=SEQUENCE_LENGTH)

    X_train_full, y_train_full, meta_train_full, X_test, y_test, meta_test = \
        chronological_split_sequences(X, y, meta, test_fraction=0.2)
    X_train, y_train, X_val, y_val = chronological_train_val_split(
        X_train_full, y_train_full, meta_train_full, val_fraction=0.15
    )
    X_train_s, X_val_s, X_test_s, scaler = scale_sequences(X_train, X_val, X_test)
    return X_train_s, X_test_s, meta_test


def cases_rmse(model, X: np.ndarray, meta: pd.DataFrame) -> float:
    """RMSE in case-count units (same log1p/expm1 + population
    conversion as dl_common.train_and_evaluate) -- the score permutation
    importance measures the degradation of."""
    pred_log = model.predict(X, verbose=0).reshape(-1)
    pred_incidence = np.clip(np.expm1(pred_log), a_min=0, a_max=None)
    pred_cases = pred_incidence / 100000 * meta["population_2022"].to_numpy()
    actual_cases = meta["actual_next_month_cases"].to_numpy()
    return float(np.sqrt(mean_squared_error(actual_cases, pred_cases)))


def permutation_feature_importance(model, X_test: np.ndarray, meta_test: pd.DataFrame,
                                    baseline_rmse: float) -> pd.DataFrame:
    rows = []
    for f_idx, feature_name in enumerate(SEQUENCE_FEATURES):
        increases = []
        for _ in range(N_REPEATS):
            X_perm = X_test.copy()
            order = RNG.permutation(len(X_perm))
            X_perm[:, :, f_idx] = X_test[order, :, f_idx]
            increases.append(cases_rmse(model, X_perm, meta_test) - baseline_rmse)
        rows.append({
            "feature": feature_name,
            "rmse_increase_mean": float(np.mean(increases)),
            "rmse_increase_std": float(np.std(increases)),
        })
    return pd.DataFrame(rows).sort_values("rmse_increase_mean", ascending=False).reset_index(drop=True)


def permutation_timestep_importance(model, X_test: np.ndarray, meta_test: pd.DataFrame,
                                     baseline_rmse: float, seq_len: int) -> pd.DataFrame:
    rows = []
    for t in range(seq_len):
        months_ago = seq_len - t  # matches dl_common.py's attention-weight labeling
        increases = []
        for _ in range(N_REPEATS):
            X_perm = X_test.copy()
            order = RNG.permutation(len(X_perm))
            X_perm[:, t, :] = X_test[order, t, :]
            increases.append(cases_rmse(model, X_perm, meta_test) - baseline_rmse)
        rows.append({
            "months_ago": months_ago,
            "rmse_increase_mean": float(np.mean(increases)),
            "rmse_increase_std": float(np.std(increases)),
        })
    return pd.DataFrame(rows).sort_values("months_ago", ascending=False).reset_index(drop=True)


def try_shap(model, X_train_s: np.ndarray, X_test_s: np.ndarray) -> bool:
    """Best-effort SHAP GradientExplainer run. Returns True on success,
    False on any failure -- version mismatches between shap and
    tensorflow are common and not worth crashing the script over, since
    the permutation results above already satisfy the XAI requirement
    on their own."""
    try:
        import shap
        bg_idx = np.random.default_rng(0).choice(len(X_train_s), size=min(50, len(X_train_s)), replace=False)
        background = X_train_s[bg_idx]
        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(X_test_s[:50])
        sv = shap_values[0] if isinstance(shap_values, list) else shap_values
        mean_abs = np.mean(np.abs(sv), axis=(0, 1))  # -> one value per feature

        order = np.argsort(mean_abs)[::-1]
        plt.figure(figsize=(7, 5))
        plt.barh([SEQUENCE_FEATURES[i] for i in order][::-1], mean_abs[order][::-1])
        plt.xlabel("mean |SHAP value|")
        plt.title("GRU: SHAP feature importance (GradientExplainer)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "shap_summary.png", dpi=150)
        plt.close()
        print(f"SHAP plot saved -> {RESULTS_DIR / 'shap_summary.png'}")
        return True
    except Exception as e:
        print(
            f"[explain_gru] SHAP GradientExplainer skipped ({type(e).__name__}: {e}). "
            f"This is a known version-sensitivity issue with SHAP's deep-learning "
            f"explainers -- the permutation importance results are the primary XAI "
            f"output regardless and are unaffected."
        )
        return False


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found -- run train_gru.py first (with the "
            f"current dl_common.py, which now saves the trained model there)."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    X_train_s, X_test_s, meta_test = rebuild_test_data()

    baseline_rmse = cases_rmse(model, X_test_s, meta_test)
    print(f"Baseline test RMSE (case-count units): {baseline_rmse:.2f}\n")

    feat_imp = permutation_feature_importance(model, X_test_s, meta_test, baseline_rmse)
    feat_imp.to_csv(RESULTS_DIR / "feature_importance_permutation.csv", index=False)
    print("Feature importance (RMSE increase when shuffled -- higher = more important):")
    print(feat_imp.to_string(index=False))

    plt.figure(figsize=(7, 5))
    plt.barh(feat_imp["feature"][::-1], feat_imp["rmse_increase_mean"][::-1],
              xerr=feat_imp["rmse_increase_std"][::-1])
    plt.xlabel("RMSE increase when shuffled (case-count units)")
    plt.title("GRU: feature importance (permutation, XAI)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_importance_permutation.png", dpi=150)
    plt.close()

    step_imp = permutation_timestep_importance(model, X_test_s, meta_test, baseline_rmse, SEQUENCE_LENGTH)
    step_imp.to_csv(RESULTS_DIR / "timestep_importance_permutation.csv", index=False)
    print("\nWhich past month matters most (RMSE increase when shuffled):")
    print(step_imp.to_string(index=False))

    plt.figure()
    plt.bar([str(m) for m in step_imp["months_ago"]], step_imp["rmse_increase_mean"],
             yerr=step_imp["rmse_increase_std"])
    plt.xlabel("months before the predicted month")
    plt.ylabel("RMSE increase when shuffled (case-count units)")
    plt.title("GRU: which past months matter most (permutation, XAI)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "timestep_importance_permutation.png", dpi=150)
    plt.close()

    print()
    try_shap(model, X_train_s, X_test_s)

    print(f"\nAll XAI outputs saved under {RESULTS_DIR}")



# --------------------------------------------------------------------
# Final model: 5-seed ensemble with division input
# --------------------------------------------------------------------
class MeanEnsemble:
    """Minimal model-like wrapper: predict() returns log1p of the MEAN
    case-count-scale incidence of all members, so cases_rmse() above
    scores exactly the ensemble forecast used in train_gru_ensemble.py
    (mean of the members' clipped incidence forecasts)."""

    def __init__(self, models):
        self.models = models

    def predict(self, X, verbose=0):
        inc = [np.clip(np.expm1(m.predict(X, verbose=0).reshape(-1)), 0, None) for m in self.models]
        return np.log1p(np.mean(inc, axis=0)).reshape(-1, 1)


def grouped_feature_importance(model, X_test, meta_test, baseline_rmse, rng):
    """12 base inputs one by one + the division one-hot block as one group."""
    from sequence_utils import DIVISION_FEATURES
    n_base = len(SEQUENCE_FEATURES)
    groups = [(name, [i]) for i, name in enumerate(SEQUENCE_FEATURES)]
    groups.append((DIVISION_GROUP, list(range(n_base, n_base + len(DIVISION_FEATURES)))))
    rows = []
    for name, cols in groups:
        increases = []
        for _ in range(N_REPEATS):
            X_perm = X_test.copy()
            order = rng.permutation(len(X_perm))
            X_perm[:, :, cols] = X_test[order][:, :, cols]
            increases.append(cases_rmse(model, X_perm, meta_test) - baseline_rmse)
        rows.append({"feature": name,
                     "rmse_increase_mean": float(np.mean(increases)),
                     "rmse_increase_std": float(np.std(increases))})
    out = pd.DataFrame(rows).sort_values("rmse_increase_mean", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def base_timestep_importance(model, X_test, meta_test, baseline_rmse, rng, seq_len):
    n_base = len(SEQUENCE_FEATURES)
    rows = []
    for t in range(seq_len):
        increases = []
        for _ in range(N_REPEATS):
            X_perm = X_test.copy()
            order = rng.permutation(len(X_perm))
            X_perm[:, t, :n_base] = X_test[order, t, :n_base]
            increases.append(cases_rmse(model, X_perm, meta_test) - baseline_rmse)
        rows.append({"months_ago": seq_len - t,
                     "rmse_increase_mean": float(np.mean(increases)),
                     "rmse_increase_std": float(np.std(increases))})
    return pd.DataFrame(rows).sort_values("months_ago", ascending=False).reset_index(drop=True)


def main_ensemble():
    import json
    from sequence_utils import prepare_dl_data
    cfg_path = ENSEMBLE_DIR / "ensemble_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{cfg_path} not found -- run train_gru_ensemble.py first.")
    with open(cfg_path) as f:
        cfg = json.load(f)
    members = [tf.keras.models.load_model(ENSEMBLE_DIR / name) for name in cfg["model_files"]]
    ensemble = MeanEnsemble(members)

    data = prepare_dl_data(use_division=True)
    X_test, meta_test = data["X_test"], data["meta_test"]

    baseline = cases_rmse(ensemble, X_test, meta_test)
    print(f"Ensemble baseline test RMSE (cases): {baseline:.2f}")

    feat = grouped_feature_importance(ensemble, X_test, meta_test, baseline, np.random.default_rng(42))
    feat.to_csv(ENSEMBLE_DIR / "feature_importance_permutation.csv", index=False)
    print("\nFeature importance, ensemble (RMSE increase when shuffled):")
    print(feat.round(1).to_string(index=False))

    plt.figure(figsize=(7, 5.4))
    plt.barh(feat["feature"][::-1], feat["rmse_increase_mean"][::-1], xerr=feat["rmse_increase_std"][::-1])
    plt.xlabel("RMSE increase when shuffled (case-count units)")
    plt.title("GRU ensemble (+ division): feature importance (permutation)")
    plt.tight_layout()
    plt.savefig(ENSEMBLE_DIR / "feature_importance_permutation.png", dpi=150)
    plt.close()

    steps = base_timestep_importance(ensemble, X_test, meta_test, baseline, np.random.default_rng(42),
                                     X_test.shape[1])
    steps.to_csv(ENSEMBLE_DIR / "timestep_importance_permutation.csv", index=False)
    print("\nWhich past month matters most (ensemble):")
    print(steps.round(1).to_string(index=False))

    plt.figure()
    plt.bar([str(m) for m in steps["months_ago"]], steps["rmse_increase_mean"], yerr=steps["rmse_increase_std"])
    plt.xlabel("months before the predicted month")
    plt.ylabel("RMSE increase when shuffled (case-count units)")
    plt.title("GRU ensemble (+ division): which past months matter most")
    plt.tight_layout()
    plt.savefig(ENSEMBLE_DIR / "timestep_importance_permutation.png", dpi=150)
    plt.close()

    # same feature analysis for every member separately -> rank stability
    per_seed = []
    for seed, m in zip(cfg["seeds"], members):
        b = cases_rmse(m, X_test, meta_test)
        fi = grouped_feature_importance(m, X_test, meta_test, b, np.random.default_rng(42))
        fi.insert(0, "seed", seed)
        per_seed.append(fi)
    per_seed = pd.concat(per_seed, ignore_index=True)
    per_seed.to_csv(ENSEMBLE_DIR / "feature_importance_per_seed.csv", index=False)
    rank_table = per_seed.pivot(index="feature", columns="seed", values="rank")
    rank_table["mean_rank"] = rank_table.mean(axis=1)
    rank_table = rank_table.sort_values("mean_rank")
    rank_table.to_csv(ENSEMBLE_DIR / "feature_rank_per_seed.csv")
    print("\nRank of each feature in each of the 5 GRUs (1 = most important):")
    print(rank_table.round(1).to_string())
    print(f"\nAll XAI outputs saved under {ENSEMBLE_DIR}")


if __name__ == "__main__":
    import sys
    if "--original" in sys.argv[1:]:
        main()
    else:
        main_ensemble()
