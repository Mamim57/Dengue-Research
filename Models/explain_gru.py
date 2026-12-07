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

NOTE: This script is written to be run manually later, e.g.:
    python "explain_gru.py"
It has NOT been executed as part of writing it.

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

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "gru"
MODEL_PATH = RESULTS_DIR / "model.keras"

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


if __name__ == "__main__":
    main()
