"""
Local demo web app for the thesis: pick a division and a month, see the
GRU model's next-month dengue case prediction, optionally edit the input
(a "what-if" scenario), and see WHY it predicted that -- a live,
per-prediction explanation.

Run locally (no hosting/deployment needed, this is a viva/defense demo):
    streamlit run app.py

Why occlusion-based explanation instead of the permutation-importance
method used in Models/explain_gru.py: permutation importance measures
how much WORSE the model's error gets when a variable is shuffled --
that requires knowing the true answer, which a live "what-if" prediction
(hypothetical future weather, or an edited historical month) does not
have. Occlusion instead asks a question that never needs a true answer:
"how much would the PREDICTION ITSELF change if this input were replaced
by its typical historical value?" That's exactly what a live demo needs.

Because the input is StandardScaler-normalized before being fed to the
model, and StandardScaler centers every feature to mean 0, replacing a
(scaled) feature's value with 0.0 is precisely "replace it with its
historical average" -- no separate lookup table needed.

NOTE: This app has NOT been run. Requires GRU to have been trained with
the current Models/train_gru.py (so both model.keras and scaler.joblib
exist under Models/results/gru/).

Requires: streamlit, tensorflow, scikit-learn, joblib, pandas, numpy
    pip install streamlit tensorflow scikit-learn joblib pandas numpy
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"
sys.path.insert(0, str(MODELS_DIR))
from sequence_utils import load_full_grid, SEQUENCE_FEATURES, SEQUENCE_LENGTH  # noqa: E402

MODEL_PATH = MODELS_DIR / "results" / "gru" / "model.keras"
SCALER_PATH = MODELS_DIR / "results" / "gru" / "scaler.joblib"

MIN_LOADING_SECONDS = 0.7  # keep the loading animation visible at least this long

st.set_page_config(page_title="Dengue Forecast (GRU + XAI)", layout="wide")


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        st.error(
            f"Missing {MODEL_PATH.name} or {SCALER_PATH.name} under "
            f"{MODEL_PATH.parent}. Run `python train_gru.py` in the "
            f"Models folder first (with the current train_gru.py, which "
            f"saves both files)."
        )
        st.stop()
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    grid = load_full_grid()
    return model, scaler, grid


model, scaler, grid = load_artifacts()
divisions = sorted(grid["division"].unique())


def find_target_options(division: str):
    """All (label, end_index) pairs for this division where a full
    gap-free SEQUENCE_LENGTH-month input window exists right before a
    real calendar month -- i.e. every month a prediction CAN be made
    for, exactly like sequence_utils.build_sequences()'s own rule."""
    g = grid[grid["division"] == division].sort_values(["year", "month"]).reset_index(drop=True)
    options = []
    for end in range(SEQUENCE_LENGTH, len(g)):
        window = g.iloc[end - SEQUENCE_LENGTH:end]
        if window[SEQUENCE_FEATURES].isna().any().any():
            continue
        target = g.iloc[end]
        label = f"{int(target['year'])}-{int(target['month']):02d}"
        options.append((label, end))
    return g, options


def predict_cases(x_seq_scaled: np.ndarray, population: float) -> float:
    """x_seq_scaled: (SEQUENCE_LENGTH, n_features), already scaled."""
    pred_log = model.predict(x_seq_scaled[np.newaxis, :, :], verbose=0)[0, 0]
    pred_incidence = max(0.0, float(np.expm1(pred_log)))
    return pred_incidence / 100000 * population


# Human-readable names for the plain-language explanation below --
# everywhere else in the codebase keeps the raw column names, this is
# purely a display-layer thing.
FEATURE_LABELS = {
    "dengue_cases": "this month's own case count",
    "temp_avg": "average temperature",
    "temp_min": "minimum temperature",
    "temp_max": "maximum temperature",
    "rainfall": "rainfall",
    "humidity": "humidity",
    "wind_speed": "wind speed",
    "surface_pressure": "atmospheric surface pressure",
    "solar_radiation": "solar radiation",
    "incidence_per_100k": "the current incidence rate",
    "monsoon_season": "the monsoon season",
    "post_monsoon_season": "the post-monsoon period",
}


def _join_readable(names: list) -> str:
    labels = [FEATURE_LABELS.get(n, n) for n in names]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " and " + labels[-1]


def build_text_explanation(
    division: str, label_choice: str, predicted_cases: float,
    feature_contrib: list, month_contrib: list, division_threshold: float,
) -> str:
    """Turns the numeric occlusion contributions into a short, plain-
    language paragraph -- no LLM call, just a template filled in from
    numbers we already computed."""
    feat_sorted = sorted(zip(SEQUENCE_FEATURES, feature_contrib), key=lambda x: x[1], reverse=True)
    top_positive = [f for f, c in feat_sorted if c > 0][:2]
    most_negative_name, most_negative_value = feat_sorted[-1]
    top_negative = [most_negative_name] if most_negative_value < 0 else []

    most_influential_month = max(month_contrib, key=lambda mc: abs(mc[1]))[0]

    # Color-coded spans: gold = the headline number, green = upward /
    # normal-risk, red = suppressing / elevated-risk, cyan = timing.
    GOLD, GREEN, RED, CYAN = "#fbbf24", "#4ade80", "#f87171", "#60d4f0"

    def tag(text, color):
        return f'<span style="color:{color}; font-weight:800;">{text}</span>'

    sentences = []
    sentences.append(
        f"For {tag(division, CYAN)}, the model predicts approximately "
        f"{tag(f'{predicted_cases:,.0f} dengue cases', GOLD)} for {label_choice}."
    )
    if top_positive:
        sentences.append(f"This forecast was pushed {tag('upward', GREEN)} mainly by {_join_readable(top_positive)}.")
    if top_negative:
        sentences.append(f"Meanwhile, {_join_readable(top_negative)} had a {tag('suppressing', RED)} effect, pulling the prediction down.")
    if most_influential_month == 1:
        sentences.append(
            f"The single most influential month was the {tag('most recent one', CYAN)} (1 month before "
            "the prediction) -- consistent with dengue's short transmission cycle, where recent "
            "conditions matter more than older ones."
        )
    else:
        sentences.append(
            f"The single most influential month was {tag(f'{most_influential_month} months before', CYAN)} "
            "the predicted month, showing this particular forecast leaned more on an earlier trend "
            "than on the most recent month alone."
        )
    if predicted_cases > division_threshold:
        sentences.append(
            f"⚠️ This is {tag('above ' + division + chr(39) + 's historical high-case threshold', RED)} "
            f"({division_threshold:,.0f} cases) -- an elevated-risk month."
        )
    else:
        sentences.append(
            f"✅ This is {tag('within ' + division + chr(39) + 's normal historical range', GREEN)} "
            f"(below its high-case threshold of {division_threshold:,.0f} cases)."
        )
    return " ".join(sentences)


st.title("🦟 Division-wise Dengue Forecast — GRU + Explainable AI")
st.caption(
    "Predicts next month's dengue cases from the previous "
    f"{SEQUENCE_LENGTH} months of weather + case data, and explains "
    "which inputs drove that specific prediction."
)

with st.sidebar:
    division = st.selectbox("Division", divisions)
    g, options = find_target_options(division)
    if not options:
        st.error("No valid input window found for this division.")
        st.stop()
    label_choice = st.selectbox(
        "Target month to predict", [o[0] for o in options], index=len(options) - 1,
        help="Loads that month's real preceding history as a starting point -- edit the table to try a what-if scenario.",
    )
    end_idx = dict(options)[label_choice]

window_df = g.iloc[end_idx - SEQUENCE_LENGTH:end_idx][["year", "month"] + SEQUENCE_FEATURES].reset_index(drop=True)
target_row = g.iloc[end_idx]
actual_cases = target_row["dengue_cases"]
population = float(target_row["population_2022"])

st.subheader(f"Input: previous {SEQUENCE_LENGTH} months for {division} (edit any value for a what-if scenario)")
# Dynamic key: switching division/target month must reset the editor to
# the newly loaded history instead of keeping a stale edited table.
editor_key = f"editor_{division}_{label_choice}"
edited = st.data_editor(window_df, num_rows="fixed", use_container_width=True, key=editor_key)

if st.button("Predict next month", type="primary"):
    x_raw = edited[SEQUENCE_FEATURES].to_numpy(dtype=float)
    if np.isnan(x_raw).any():
        st.error("Every cell must have a value -- fill in any blanks and try again.")
        st.stop()

    # Full-screen blurred loading overlay while the model + explanation
    # run. st.empty() lets us render this immediately, then swap it out
    # once the (~1 second) computation below finishes -- Streamlit
    # streams UI updates as they happen, so this really does show before
    # the heavy work starts, not after.
    loading = st.empty()
    loading_started_at = time.monotonic()
    loading.markdown(
        """
        <style>
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.55; } }
        </style>
        <div style="position:fixed; inset:0; width:100vw; height:100vh;
                    background:rgba(15,10,30,0.6); backdrop-filter:blur(10px);
                    -webkit-backdrop-filter:blur(10px); z-index:9999;
                    display:flex; flex-direction:column; align-items:center; justify-content:center;">
          <div style="width:78px; height:78px; border-radius:50%;
                      border:6px solid rgba(255,255,255,0.15);
                      border-top:6px solid #fbbf24; border-right:6px solid #a855f7;
                      border-bottom:6px solid #60d4f0;
                      animation: spin 0.85s linear infinite;"></div>
          <div style="margin-top:24px; font-size:21px; font-weight:700; color:#ffffff;
                      font-family:'Segoe UI', Tahoma, sans-serif; letter-spacing:0.3px;
                      animation: pulse 1.3s ease-in-out infinite;">
            🦟 Analyzing dengue risk factors...
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    x_scaled = scaler.transform(x_raw)
    predicted_cases = predict_cases(x_scaled, population)

    # --- Occlusion-based local explanation (see module docstring) ---
    feature_contrib = []
    for f_idx, name in enumerate(SEQUENCE_FEATURES):
        x_mod = x_scaled.copy()
        x_mod[:, f_idx] = 0.0
        feature_contrib.append(predicted_cases - predict_cases(x_mod, population))

    month_contrib = []
    for t in range(SEQUENCE_LENGTH):
        x_mod = x_scaled.copy()
        x_mod[t, :] = 0.0
        months_ago = SEQUENCE_LENGTH - t
        month_contrib.append((months_ago, predicted_cases - predict_cases(x_mod, population)))

    # A short, guaranteed-minimum display time so the animation actually
    # registers instead of flickering for a fraction of a second on a
    # fast machine -- purely a UX touch for the demo.
    elapsed = time.monotonic() - loading_started_at
    if elapsed < MIN_LOADING_SECONDS:
        time.sleep(MIN_LOADING_SECONDS - elapsed)
    loading.empty()  # remove the blurred overlay now that everything is ready

    m1, m2 = st.columns(2)
    m1.metric("Predicted dengue cases (next month)", f"{predicted_cases:,.0f}")
    if pd.notna(actual_cases):
        m2.metric("Actually reported cases (this historical month)", f"{actual_cases:,.0f}")
    else:
        m2.metric("Actually reported cases", "not available")

    # --- Plain-language summary (template-filled, no LLM call) ---
    division_threshold = float(g["dengue_cases"].quantile(0.75))
    explanation_text = build_text_explanation(
        division, label_choice, predicted_cases, feature_contrib, month_contrib, division_threshold,
    )
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #1e1b4b 0%, #4c1d95 45%, #7e22ce 100%);
                    padding: 26px 30px; border-radius: 18px; margin: 20px 0;
                    box-shadow: 0 10px 30px rgba(124, 58, 237, 0.35);
                    border: 1px solid rgba(255,255,255,0.12);">
          <div style="font-weight:800; font-size:20px; letter-spacing:0.5px; margin-bottom:12px;
                      color:#ffffff; text-transform:uppercase;">
            📋 Explanation
          </div>
          <div style="font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                      font-size:16px; line-height:1.85; color:#f5f3ff; font-weight:500;">
            {explanation_text}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Why: which input variables mattered")
        feat_df = (
            pd.DataFrame({"feature": SEQUENCE_FEATURES, "contribution": feature_contrib})
            .sort_values("contribution")
            .set_index("feature")
        )
        st.bar_chart(feat_df)
    with c2:
        st.subheader("Why: which past month mattered")
        month_df = (
            pd.DataFrame(month_contrib, columns=["months_ago", "contribution"])
            .sort_values("months_ago", ascending=False)
            .set_index("months_ago")
        )
        st.bar_chart(month_df)

    st.caption(
        "Contribution = how much the prediction would DROP if that input were "
        "replaced by its typical historical value (mean, since inputs are "
        "standardized before reaching the model). A tall positive bar means "
        "that specific input pushed THIS prediction up; without it, the "
        "prediction would have been lower."
    )
