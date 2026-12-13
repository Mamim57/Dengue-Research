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

Model (updated after the pre-defence review): a 5-seed ENSEMBLE of the
GRU that also receives the division as a one-hot input
(Models/train_gru_ensemble.py). The forecast is the mean of the five
GRUs' case-count forecasts. The division one-hot is not standardized and
is never occluded -- it identifies WHICH division is being forecast, it
is not a driver -- so occlusion still explains the 12 climate/dengue
inputs exactly as before. If the ensemble files are missing, the app
falls back to the original single GRU (Models/results/gru/).

UI redesign note: only the presentation layer changed (layout, cards,
charts, labels). The original UI is kept in app_original_backup.py.

Requires: streamlit, tensorflow, scikit-learn, joblib, pandas, numpy, altair
"""

import json
import sys
import time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"
sys.path.insert(0, str(MODELS_DIR))
from sequence_utils import (  # noqa: E402
    load_full_grid, division_onehot, SEQUENCE_FEATURES, SEQUENCE_LENGTH,
)

ENSEMBLE_DIR = MODELS_DIR / "results" / "with_division" / "gru_ensemble"
ENSEMBLE_CONFIG_PATH = ENSEMBLE_DIR / "ensemble_config.json"
# Original single GRU without division input (fallback only)
LEGACY_DIR = MODELS_DIR / "results" / "gru"

MIN_LOADING_SECONDS = 0.7  # keep the loading animation visible at least this long

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Chart colors (validated reference palette): diverging blue <-> red for
# attribution, blue / orange categorical pair for reported vs predicted.
C_UP = "#e34948"        # pushes predicted cases UP
C_DOWN = "#2a78d6"      # pulls predicted cases DOWN
C_ACTUAL = "#2a78d6"    # reported cases
C_PRED = "#eb6834"      # model prediction
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
FONT = "Inter, Segoe UI, system-ui, sans-serif"

st.set_page_config(page_title="Dengue Forecasting | GRU + XAI",
                   page_icon=":material/monitoring:", layout="wide")


# ====================================================================
# Styling
# ====================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
    .stMarkdown, .stMarkdown div {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }
    /* keep Streamlit's icon font intact */
    [data-testid="stIconMaterial"], .material-symbols-rounded {
        font-family: 'Material Symbols Rounded' !important;
    }
    .block-container { padding-top: 3.4rem; padding-bottom: 2.5rem; max-width: 1240px; }

    /* ---------- Header ---------- */
    .hdr { background: #0d2a52; border-radius: 14px; padding: 28px 32px 24px; color: #fff;
           position: relative; overflow: hidden; }
    .hdr::after { content: ""; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
                  border-radius: 50%; background: radial-gradient(circle, rgba(42,120,214,0.45), rgba(42,120,214,0) 70%); }
    .hdr .over { font-size: 12px; font-weight: 700; letter-spacing: 1.4px; text-transform: uppercase;
                 color: #8fb8ea; margin-bottom: 8px; }
    .hdr h1 { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; font-size: 28px; line-height: 1.25; font-weight: 800; color: #fff; margin: 0; padding: 0;
              letter-spacing: -0.3px; }
    .hdr p { color: #c9d8ec; font-size: 15px; line-height: 1.6; margin: 8px 0 0; max-width: 820px; }

    .kpis { display: grid; grid-template-columns: repeat(5, 1fr); background: #fff;
            border: 1px solid #e4e6ea; border-radius: 12px; margin: 14px 0 18px; }
    .kpi { padding: 14px 18px; border-right: 1px solid #eceef1; }
    .kpi:last-child { border-right: none; }
    .kpi .k { font-size: 11.5px; font-weight: 600; letter-spacing: 0.6px; text-transform: uppercase; color: #6b6a66; }
    .kpi .v { font-size: 20px; font-weight: 700; color: #0b0b0b; margin-top: 3px; }
    .kpi .s { font-size: 12px; color: #898781; margin-top: 1px; }

    /* ---------- Workflow ---------- */
    .flow { display: flex; gap: 0; background: #fff; border: 1px solid #e4e6ea; border-radius: 12px;
            margin-bottom: 18px; overflow: hidden; }
    .flow .f { flex: 1; padding: 13px 18px; display: flex; gap: 12px; align-items: flex-start;
               border-right: 1px solid #eceef1; }
    .flow .f:last-child { border-right: none; }
    .flow .n { flex: none; width: 24px; height: 24px; border-radius: 6px; background: #e8f1fc; color: #1c5cab;
               font-weight: 700; font-size: 13px; display: flex; align-items: center; justify-content: center; }
    .flow .t { font-weight: 600; font-size: 14px; color: #0b0b0b; }
    .flow .d { font-size: 13px; color: #52514e; margin-top: 2px; line-height: 1.45; }

    /* ---------- Sections ---------- */
    .sec { display: flex; align-items: baseline; gap: 10px; margin: 22px 0 4px; }
    .sec .no { font-size: 12px; font-weight: 700; color: #1c5cab; background: #e8f1fc; border-radius: 5px;
               padding: 2px 7px; letter-spacing: 0.4px; }
    .sec .ti { font-size: 19px; font-weight: 700; color: #0b0b0b; letter-spacing: -0.2px; }
    .sub { color: #52514e; font-size: 14px; margin: 0 0 10px; line-height: 1.55; }
    .key { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 5px 0 0; vertical-align: 0; }

    /* ---------- Result cards ---------- */
    .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 6px 0 6px; }
    .card { background: #fff; border: 1px solid #e4e6ea; border-radius: 12px; padding: 16px 18px; }
    .card .label { color: #6b6a66; font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.6px;
                   display: flex; align-items: center; gap: 7px; }
    .card .value { color: #0b0b0b; font-size: 30px; font-weight: 700; margin-top: 6px; line-height: 1.1;
                   letter-spacing: -0.5px; }
    .card .note { color: #898781; font-size: 12.5px; margin-top: 6px; }
    .pill { display: inline-flex; align-items: center; gap: 7px; border-radius: 999px; padding: 5px 13px;
            font-weight: 700; font-size: 15px; margin-top: 8px; }
    .pill .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
    .pill.high { background: #fbeaea; color: #b42727; }
    .pill.ok { background: #e7f5e7; color: #006300; }

    .interp { background: #fff; border: 1px solid #e4e6ea; border-left: 4px solid #0d2a52; border-radius: 12px;
              padding: 18px 22px; }
    .interp .h { font-size: 11.5px; font-weight: 700; color: #6b6a66; letter-spacing: 0.8px;
                 text-transform: uppercase; margin-bottom: 8px; }
    .interp .b { color: #1f2328; font-size: 15.5px; line-height: 1.75; }

    .guide { background: #f4f7fb; border: 1px solid #e1e8f2; border-radius: 10px; padding: 11px 15px;
             color: #2b3a4e; font-size: 13.5px; line-height: 1.6; margin-bottom: 6px; }
    .chart-h { font-size: 15px; font-weight: 700; color: #0b0b0b; margin: 10px 0 2px; }
    .chart-s { font-size: 13px; color: #6b6a66; margin-bottom: 6px; }

    .empty { background: #fff; border: 1px dashed #c3c2b7; border-radius: 12px; padding: 22px; text-align: center;
             color: #52514e; font-size: 14.5px; margin-top: 6px; }
    .foot { margin-top: 30px; padding-top: 14px; border-top: 1px solid #e4e6ea; color: #898781; font-size: 12.5px;
            line-height: 1.7; }
    .foot b { color: #52514e; font-weight: 600; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e4e6ea; }
    .sb-h { font-size: 12px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; color: #6b6a66;
            margin: 4px 0 6px; }
    .sb-list { font-size: 13px; color: #52514e; line-height: 1.6; }
    .sb-list div { display: flex; justify-content: space-between; border-bottom: 1px solid #f0f1f3; padding: 5px 0; }
    .sb-list div span:last-child { color: #0b0b0b; font-weight: 600; text-align: right; }

    @media (max-width: 900px) {
        .cards, .kpis { grid-template-columns: repeat(2, 1fr); }
        .flow { flex-direction: column; }
        .flow .f { border-right: none; border-bottom: 1px solid #eceef1; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ====================================================================
# Model + data (unchanged logic)
# ====================================================================
@st.cache_resource
def load_artifacts():
    """Returns (models, scaler, grid, uses_division, metrics_path)."""
    if ENSEMBLE_CONFIG_PATH.exists():
        with open(ENSEMBLE_CONFIG_PATH) as f:
            cfg = json.load(f)
        if cfg["base_features"] != SEQUENCE_FEATURES:
            st.error("Ensemble feature order does not match sequence_utils.SEQUENCE_FEATURES.")
            st.stop()
        models = [tf.keras.models.load_model(ENSEMBLE_DIR / name) for name in cfg["model_files"]]
        scaler = joblib.load(ENSEMBLE_DIR / "scaler.joblib")
        return models, scaler, load_full_grid(), True, ENSEMBLE_DIR / "metrics.json"
    if (LEGACY_DIR / "model.keras").exists() and (LEGACY_DIR / "scaler.joblib").exists():
        models = [tf.keras.models.load_model(LEGACY_DIR / "model.keras")]
        scaler = joblib.load(LEGACY_DIR / "scaler.joblib")
        return models, scaler, load_full_grid(), False, LEGACY_DIR / "metrics.json"
    st.error(
        "No trained model found. Run `python train_gru_ensemble.py` in the "
        "Models folder first."
    )
    st.stop()


@st.cache_data
def load_metrics(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


models, scaler, grid, USES_DIVISION, metrics_path = load_artifacts()
metrics = load_metrics(str(metrics_path))
MODEL_LABEL = f"GRU ensemble ({len(models)} seeds)" if len(models) > 1 else "GRU"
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


def predict_cases_batch(x_batch_scaled: np.ndarray, division: str, population: float) -> np.ndarray:
    """x_batch_scaled: (n, SEQUENCE_LENGTH, 12), already scaled. Adds the
    division one-hot (if the model uses it), runs every ensemble member
    and returns the mean case-count forecast for each of the n inputs."""
    x = np.asarray(x_batch_scaled, dtype=float)
    if USES_DIVISION:
        x = np.concatenate([x, division_onehot([division] * len(x), x.shape[1])], axis=2)
    per_model = []
    for m in models:
        pred_log = m.predict(x, verbose=0).reshape(-1)
        per_model.append(np.clip(np.expm1(pred_log), 0, None) / 100000 * population)
    return np.mean(per_model, axis=0)


# ====================================================================
# Human-readable names (display layer only)
# ====================================================================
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

CHART_LABELS = {
    "dengue_cases": "Dengue cases",
    "temp_avg": "Average temperature",
    "temp_min": "Minimum temperature",
    "temp_max": "Maximum temperature",
    "rainfall": "Rainfall",
    "humidity": "Relative humidity",
    "wind_speed": "Wind speed",
    "surface_pressure": "Surface pressure",
    "solar_radiation": "Solar radiation",
    "incidence_per_100k": "Incidence per 100k",
    "monsoon_season": "Monsoon season (Jun–Sep)",
    "post_monsoon_season": "Post-monsoon (Oct–Nov)",
}

COLUMN_LABELS = {
    "dengue_cases": "Dengue cases",
    "temp_avg": "Avg temp (°C)",
    "temp_min": "Min temp (°C)",
    "temp_max": "Max temp (°C)",
    "rainfall": "Rainfall (mm)",
    "humidity": "Humidity (%)",
    "wind_speed": "Wind (m/s)",
    "surface_pressure": "Pressure (kPa)",
    "solar_radiation": "Solar rad. (MJ/m²/day)",
    "incidence_per_100k": "Cases / 100k",
    "monsoon_season": "Monsoon (1 = yes)",
    "post_monsoon_season": "Post-monsoon (1 = yes)",
}


def month_label(year, month) -> str:
    return f"{MONTH_NAMES[int(month) - 1]} {int(year)}"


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

    # Same color meaning as the charts: red = raises cases, blue = lowers.
    NUM, UP, DOWN, KEY, OK = "#b4471f", "#b42727", "#1c5cab", "#0d2a52", "#006300"

    def tag(text, color):
        return f'<span style="color:{color}; font-weight:700;">{text}</span>'

    sentences = []
    sentences.append(
        f"For {tag(division, KEY)}, the model predicts approximately "
        f"{tag(f'{predicted_cases:,.0f} dengue cases', NUM)} for {label_choice}."
    )
    if top_positive:
        sentences.append(f"This forecast was pushed {tag('upward', UP)} mainly by {_join_readable(top_positive)}.")
    if top_negative:
        sentences.append(f"Meanwhile, {_join_readable(top_negative)} had a {tag('suppressing', DOWN)} effect, pulling the prediction down.")
    if most_influential_month == 1:
        sentences.append(
            f"The single most influential month was the {tag('most recent one', KEY)} (1 month before "
            "the prediction), consistent with dengue's short transmission cycle, where recent "
            "conditions matter more than older ones."
        )
    else:
        sentences.append(
            f"The single most influential month was {tag(f'{most_influential_month} months before', KEY)} "
            "the predicted month, showing this particular forecast leaned more on an earlier trend "
            "than on the most recent month alone."
        )
    if predicted_cases > division_threshold:
        sentences.append(
            f"This is {tag('above ' + division + chr(39) + 's historical high-case threshold', UP)} "
            f"({division_threshold:,.0f} cases), indicating an elevated-risk month."
        )
    else:
        sentences.append(
            f"This is {tag('within ' + division + chr(39) + 's normal historical range', OK)} "
            f"(below its high-case threshold of {division_threshold:,.0f} cases)."
        )
    return " ".join(sentences)


# ====================================================================
# Charts (Altair)
# ====================================================================
def _style(chart, height: int):
    return (
        chart.properties(height=height)
        .configure(font=FONT, background="#ffffff", padding={"left": 8, "right": 14, "top": 10, "bottom": 6})
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=INK_2, titleColor=MUTED, labelFontSize=12, titleFontSize=12,
            gridColor=GRID, domainColor=AXIS, tickColor=AXIS, titleFontWeight="normal",
        )
        .configure_legend(
            orient="top", title=None, labelFontSize=12.5, labelColor=INK_2,
            symbolSize=120, direction="horizontal",
        )
    )


def trend_chart(g: pd.DataFrame, end_idx: int, predicted_cases):
    """Reported monthly cases for the 12 months up to the target month,
    plus (after a forecast is run) the model's prediction for the target."""
    start = max(0, end_idx - 12)
    hist = g.iloc[start:end_idx + 1][["year", "month", "dengue_cases"]].copy()
    hist["date"] = pd.to_datetime(dict(year=hist["year"], month=hist["month"], day=1))
    hist["Month"] = [month_label(y, m) for y, m in zip(hist["year"], hist["month"])]
    hist["Series"] = "Reported cases"
    hist["Cases"] = hist["dengue_cases"]
    hist = hist.dropna(subset=["Cases"])

    color_scale = alt.Scale(domain=["Reported cases", "Model prediction"], range=[C_ACTUAL, C_PRED])
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount="month",
                                                   grid=False, labelOverlap=True))
    y = alt.Y("Cases:Q", title="Monthly dengue cases", axis=alt.Axis(format=",d", tickCount=5))
    tooltip = [alt.Tooltip("Series:N", title="Series"), alt.Tooltip("Month:N"),
               alt.Tooltip("Cases:Q", format=",.0f")]

    line = alt.Chart(hist).mark_line(strokeWidth=2).encode(
        x=x, y=y, color=alt.Color("Series:N", scale=color_scale))
    pts = alt.Chart(hist).mark_point(filled=True, size=60, stroke="#ffffff", strokeWidth=2, opacity=1).encode(
        x=x, y=y, color=alt.Color("Series:N", scale=color_scale), tooltip=tooltip)
    layers = [line, pts]

    if predicted_cases is not None:
        target = g.iloc[end_idx]
        prev = g.iloc[end_idx - 1]
        t_date = pd.Timestamp(int(target["year"]), int(target["month"]), 1)
        p_date = pd.Timestamp(int(prev["year"]), int(prev["month"]), 1)
        pred_df = pd.DataFrame({
            "date": [p_date, t_date],
            "Cases": [float(prev["dengue_cases"]), predicted_cases],
            "Series": ["Model prediction", "Model prediction"],
            "Month": [month_label(prev["year"], prev["month"]), month_label(target["year"], target["month"])],
        })
        dash = alt.Chart(pred_df).mark_line(strokeWidth=2, strokeDash=[5, 4]).encode(
            x=x, y=y, color=alt.Color("Series:N", scale=color_scale))
        mark = alt.Chart(pred_df.iloc[[1]]).mark_point(
            filled=True, size=200, shape="diamond", stroke="#ffffff", strokeWidth=2, opacity=1).encode(
            x=x, y=y, color=alt.Color("Series:N", scale=color_scale), tooltip=tooltip)
        lbl = alt.Chart(pred_df.iloc[[1]]).mark_text(
            dy=-16, fontSize=12.5, fontWeight=600, color=INK).encode(
            x=x, y=y, text=alt.Text("Cases:Q", format=",.0f"))
        layers += [dash, mark, lbl]

    return _style(alt.layer(*layers), 290)


def contribution_chart(df: pd.DataFrame, label_col: str, sort_order, horizontal: bool):
    """Diverging bar chart: red = raised the prediction, blue = lowered it.
    Bar length = number of predicted cases the input added/removed."""
    df = df.copy()
    df["Effect"] = np.where(df["contribution"] >= 0, "Raises predicted cases", "Lowers predicted cases")
    df["Value"] = df["contribution"].map(lambda v: f"{v:+,.0f}")
    color = alt.Color("Effect:N", legend=None, scale=alt.Scale(
        domain=["Raises predicted cases", "Lowers predicted cases"], range=[C_UP, C_DOWN]))
    tooltip = [alt.Tooltip(f"{label_col}:N", title="Input"),
               alt.Tooltip("Value:N", title="Change in prediction (cases)"),
               alt.Tooltip("Effect:N", title="Direction")]

    max_abs = float(df["contribution"].abs().max()) or 1.0
    domain = [-max_abs * 1.3, max_abs * 1.3]

    if horizontal:
        cat = alt.Y(f"{label_col}:N", sort=sort_order, title=None,
                    axis=alt.Axis(labelLimit=220, labelFontSize=12.5, labelColor=INK, ticks=False, domain=False,
                                  labelPadding=8))
        val = alt.X("contribution:Q", title="Change in predicted cases",
                    scale=alt.Scale(domain=domain), axis=alt.Axis(format="+,d", tickCount=5))
        bars = alt.Chart(df).mark_bar(cornerRadius=3, height=16).encode(y=cat, x=val, color=color, tooltip=tooltip)
        pos = alt.Chart(df[df["contribution"] >= 0]).mark_text(align="left", dx=5, fontSize=12, color=INK_2).encode(
            y=cat, x=val, text="Value:N")
        neg = alt.Chart(df[df["contribution"] < 0]).mark_text(align="right", dx=-5, fontSize=12, color=INK_2).encode(
            y=cat, x=val, text="Value:N")
        height = 32 * len(df) + 20
    else:
        cat = alt.X(f"{label_col}:N", sort=sort_order, title=None,
                    axis=alt.Axis(labelAngle=0, labelFontSize=12, labelColor=INK, ticks=False,
                                  labelOverlap=False, labelExpr="split(datum.label, ' ')"))
        val = alt.Y("contribution:Q", title="Change in predicted cases",
                    scale=alt.Scale(domain=domain), axis=alt.Axis(format="+,d", tickCount=5))
        bars = alt.Chart(df).mark_bar(cornerRadius=3, width={"band": 0.55}).encode(x=cat, y=val, color=color, tooltip=tooltip)
        pos = alt.Chart(df[df["contribution"] >= 0]).mark_text(baseline="bottom", dy=-4, fontSize=12, color=INK_2).encode(
            x=cat, y=val, text="Value:N")
        neg = alt.Chart(df[df["contribution"] < 0]).mark_text(baseline="top", dy=4, fontSize=12, color=INK_2).encode(
            x=cat, y=val, text="Value:N")
        height = 32 * 12 + 20

    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=AXIS, strokeWidth=1.5)
    zero = zero.encode(x="z:Q") if horizontal else zero.encode(y="z:Q")
    return _style(alt.layer(bars, zero, pos, neg), height)


def section(no: str, title: str):
    st.markdown(f'<div class="sec"><span class="no">{no}</span><span class="ti">{title}</span></div>',
                unsafe_allow_html=True)


# ====================================================================
# Header
# ====================================================================
r2 = f"{metrics['R2']:.3f}" if metrics else "–"
mae = f"{metrics['MAE']:,.0f}" if metrics else "–"
rmse = f"{metrics['RMSE']:,.0f}" if metrics else "–"
n_test = f"{metrics['n_test']}" if metrics else "–"

st.markdown(
    f"""
    <div class="hdr">
      <div class="over">Climate-informed disease forecasting &nbsp;·&nbsp; Explainable AI</div>
      <h1>Division-wise Dengue Forecasting in Bangladesh</h1>
      <p>An ensemble of five GRU neural networks forecasts next month's dengue cases for each of the eight divisions from the
         preceding {SEQUENCE_LENGTH} months of climate and surveillance data, and explains which inputs drove
         each forecast.</p>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="k">Model</div><div class="v">GRU</div><div class="s">{"5-seed ensemble" if len(models) > 1 else "Recurrent neural network"}</div></div>
      <div class="kpi"><div class="k">R² (test)</div><div class="v">{r2}</div><div class="s">Variance explained</div></div>
      <div class="kpi"><div class="k">MAE (test)</div><div class="v">{mae}</div><div class="s">Avg. error in cases</div></div>
      <div class="kpi"><div class="k">RMSE (test)</div><div class="v">{rmse}</div><div class="s">{n_test} held-out forecasts</div></div>
      <div class="kpi"><div class="k">Coverage</div><div class="v">8 divisions</div><div class="s">Aug 2019 – Jul 2026</div></div>
    </div>
    <div class="flow">
      <div class="f"><div class="n">1</div><div><div class="t">Select</div>
        <div class="d">Choose a division and the target month in the left panel.</div></div></div>
      <div class="f"><div class="n">2</div><div><div class="t">Forecast</div>
        <div class="d">The model reads the previous {SEQUENCE_LENGTH} months and predicts the case count.</div></div></div>
      <div class="f"><div class="n">3</div><div><div class="t">Interpret</div>
        <div class="d">Compare with reported cases and review the factors behind the forecast.</div></div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ====================================================================
# Sidebar
# ====================================================================
with st.sidebar:
    st.markdown('<div class="sb-h">Forecast settings</div>', unsafe_allow_html=True)
    division = st.selectbox("Division", divisions)
    g, options = find_target_options(division)
    if not options:
        st.error("No valid input window found for this division.")
        st.stop()
    labels = [o[0] for o in options]
    label_choice = st.selectbox(
        "Target month", labels, index=len(options) - 1,
        format_func=lambda s: month_label(s[:4], s[5:]),
        help=f"The model uses the {SEQUENCE_LENGTH} months before this month as input.",
    )
    end_idx = dict(options)[label_choice]
    predict_clicked = st.button("Run forecast", type="primary", icon=":material/play_arrow:", width="stretch")

    st.markdown('<div style="height:18px"></div><div class="sb-h">Model details</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sb-list">
          <div><span>Architecture</span><span>GRU (32) + Dense{" ×" + str(len(models)) if len(models) > 1 else ""}</span></div>
          <div><span>Input window</span><span>{SEQUENCE_LENGTH} months × {len(SEQUENCE_FEATURES)} features{" + division" if USES_DIVISION else ""}</span></div>
          <div><span>Target</span><span>Next-month cases</span></div>
          <div><span>Train / test split</span><span>Chronological</span></div>
          <div><span>Explanation</span><span>Occlusion</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:14px"></div><div class="sb-h">Data sources</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sb-list" style="line-height:1.65">DGHS daily dengue situation reports<br>'
        'NASA POWER daily climate data<br>BBS Population Census 2022</div>',
        unsafe_allow_html=True,
    )

window_df = g.iloc[end_idx - SEQUENCE_LENGTH:end_idx][["year", "month"] + SEQUENCE_FEATURES].reset_index(drop=True)
target_row = g.iloc[end_idx]
actual_cases = target_row["dengue_cases"]
population = float(target_row["population_2022"])
target_name = month_label(target_row["year"], target_row["month"])
first_in, last_in = window_df.iloc[0], window_df.iloc[-1]
window_name = f"{month_label(first_in['year'], first_in['month'])} – {month_label(last_in['year'], last_in['month'])}"

# ====================================================================
# Input data (editable)
# ====================================================================
editor_key = f"editor_{division}_{label_choice}"
with st.expander(f"Model input: {division}, {window_name}  ·  view or edit for a what-if scenario",
                 icon=":material/table_chart:"):
    st.caption("Recorded monthly values used as model input. Edit any cell to test a hypothetical scenario, "
               "then select **Run forecast**.")
    col_cfg = {"year": st.column_config.NumberColumn("Year", format="%d", disabled=True),
               "month": st.column_config.NumberColumn("Month", format="%d", disabled=True)}
    for f in SEQUENCE_FEATURES:
        col_cfg[f] = st.column_config.NumberColumn(COLUMN_LABELS.get(f, f), format="%.2f")
    edited = st.data_editor(window_df, num_rows="fixed", width="stretch", key=editor_key,
                            column_config=col_cfg, hide_index=True)

# ====================================================================
# Prediction (unchanged logic)
# ====================================================================
result = None
if predict_clicked:
    x_raw = edited[SEQUENCE_FEATURES].to_numpy(dtype=float)
    if np.isnan(x_raw).any():
        st.error("Every cell must have a value. Fill in any blanks and try again.")
        st.stop()

    loading = st.empty()
    loading_started_at = time.monotonic()
    loading.markdown(
        """
        <style>
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        </style>
        <div style="position:fixed; inset:0; width:100vw; height:100vh;
                    background:rgba(13,42,82,0.35); backdrop-filter:blur(6px);
                    -webkit-backdrop-filter:blur(6px); z-index:9999;
                    display:flex; align-items:center; justify-content:center;">
          <div style="background:#fff; border-radius:12px; padding:22px 28px; display:flex; gap:14px;
                      align-items:center; box-shadow:0 12px 32px rgba(13,42,82,0.25);
                      font-family:Inter, 'Segoe UI', sans-serif;">
            <div style="width:26px; height:26px; border-radius:50%; border:3px solid #e1e8f2;
                        border-top-color:#2a78d6; animation: spin 0.8s linear infinite;"></div>
            <div>
              <div style="font-weight:700; font-size:15px; color:#0b0b0b;">Running forecast</div>
              <div style="font-size:13px; color:#6b6a66; margin-top:2px;">Computing prediction and explanations…</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    x_scaled = scaler.transform(x_raw)

    # --- Occlusion-based local explanation (see module docstring) ---
    # All variants go through the models in ONE batch: [original,
    # each feature set to its training mean, each month set to its
    # training mean]. Only the 12 scaled inputs are occluded; the
    # division one-hot is added inside predict_cases_batch unchanged.
    variants = [x_scaled]
    for f_idx in range(len(SEQUENCE_FEATURES)):
        x_mod = x_scaled.copy()
        x_mod[:, f_idx] = 0.0
        variants.append(x_mod)
    for t in range(SEQUENCE_LENGTH):
        x_mod = x_scaled.copy()
        x_mod[t, :] = 0.0
        variants.append(x_mod)
    preds = predict_cases_batch(np.stack(variants), division, population)

    predicted_cases = float(preds[0])
    n_f = len(SEQUENCE_FEATURES)
    feature_contrib = [predicted_cases - float(p) for p in preds[1:1 + n_f]]
    month_contrib = [(SEQUENCE_LENGTH - t, predicted_cases - float(preds[1 + n_f + t]))
                     for t in range(SEQUENCE_LENGTH)]

    elapsed = time.monotonic() - loading_started_at
    if elapsed < MIN_LOADING_SECONDS:
        time.sleep(MIN_LOADING_SECONDS - elapsed)
    loading.empty()

    division_threshold = float(g["dengue_cases"].quantile(0.75))
    result = dict(predicted=predicted_cases, feature_contrib=feature_contrib,
                  month_contrib=month_contrib, threshold=division_threshold)

FOOTER = (
    '<div class="foot"><b>Data:</b> DGHS daily dengue reports (Aug 2019 – Jul 2026), NASA POWER daily climate '
    'variables, BBS Population Census 2022. &nbsp;<b>Method:</b> mean of five GRUs (seeds 1, 7, 42, 123, 2024) trained on '
    f'log-transformed incidence per 100k, with the division as a one-hot input and a chronological '
    f'train/test split; {SEQUENCE_LENGTH}-month input window. &nbsp;<b>Explanation:</b> '
    'occlusion-based local attribution, where each input is replaced by its training mean and the change in the '
    'forecast is measured. &nbsp;<b>High-case threshold:</b> 75th percentile of the division\'s monthly cases.</div>'
)

# ====================================================================
# Before a forecast is run
# ====================================================================
if result is None:
    section("01", f"Recent dengue activity in {division}")
    st.markdown(f'<div class="sub">Reported monthly cases over the past year. Select <b>Run forecast</b> to '
                f'predict <b>{target_name}</b>.</div>', unsafe_allow_html=True)
    st.altair_chart(trend_chart(g, end_idx, None), width="stretch")
    st.markdown(f'<div class="empty">No forecast yet. Choose a division and target month, then select '
                f'<b>Run forecast</b> to see the prediction for <b>{target_name}</b> and its explanation.</div>',
                unsafe_allow_html=True)
    st.markdown(FOOTER, unsafe_allow_html=True)
    st.stop()

predicted_cases = result["predicted"]
division_threshold = result["threshold"]

# ====================================================================
# 01  Forecast summary
# ====================================================================
if pd.notna(actual_cases):
    actual_txt, actual_note = f"{actual_cases:,.0f}", "Officially reported (DGHS)"
    diff = predicted_cases - actual_cases
    diff_txt = f"{diff:+,.0f}"
    diff_note = (f"{abs(diff) / actual_cases * 100:.0f}% {'above' if diff > 0 else 'below'} reported"
                 if actual_cases > 0 else "Reported count was 0")
else:
    actual_txt, actual_note = "N/A", "Not yet reported"
    diff_txt, diff_note = "–", "No reported value to compare"

high = predicted_cases > division_threshold
pill = ('<span class="pill high"><span class="dot"></span>High risk</span>' if high
        else '<span class="pill ok"><span class="dot"></span>Normal</span>')

section("01", f"Forecast summary: {division}, {target_name}")
st.markdown(f'<div class="sub">Input window: {window_name}.</div>', unsafe_allow_html=True)
st.markdown(
    f"""
    <div class="cards">
      <div class="card"><div class="label"><span class="key" style="background:{C_PRED}"></span>Predicted cases</div>
        <div class="value">{predicted_cases:,.0f}</div><div class="note">{MODEL_LABEL} forecast</div></div>
      <div class="card"><div class="label"><span class="key" style="background:{C_ACTUAL}"></span>Reported cases</div>
        <div class="value">{actual_txt}</div><div class="note">{actual_note}</div></div>
      <div class="card"><div class="label">Forecast error</div>
        <div class="value">{diff_txt}</div><div class="note">{diff_note}</div></div>
      <div class="card"><div class="label">Risk level</div>
        <div>{pill}</div><div class="note">Threshold for {division}: {division_threshold:,.0f} cases</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)
if end_idx == len(g) - 1:
    st.caption("Note: this is the most recent month in the dataset, so its reported count may cover only part of the month.")

# ====================================================================
# 02  Trend
# ====================================================================
section("02", "Recent trend and forecast")
st.markdown(
    f'<div class="sub">The <span class="key" style="background:{C_ACTUAL}"></span><b>blue line</b> shows reported '
    f'monthly cases. The <span class="key" style="background:{C_PRED}"></span><b>orange diamond</b> is the model\'s '
    f'forecast for {target_name}; the closer it sits to the reported value, the more accurate the forecast.</div>',
    unsafe_allow_html=True,
)
st.altair_chart(trend_chart(g, end_idx, predicted_cases), width="stretch")

# ====================================================================
# 03  Explanation
# ====================================================================
section("03", "Why the model made this forecast")
explanation_text = build_text_explanation(
    division, target_name, predicted_cases, result["feature_contrib"], result["month_contrib"], division_threshold,
)
st.markdown(f'<div class="interp"><div class="h">Interpretation</div><div class="b">{explanation_text}</div></div>',
            unsafe_allow_html=True)

st.markdown(
    '<div style="height:12px"></div><div class="guide"><b>How to read the charts.</b> Each input is replaced, one at '
    'a time, by its historical average and the forecast is recomputed. '
    f'<span class="key" style="background:{C_UP}"></span><b>Red</b> bars raised the predicted cases; '
    f'<span class="key" style="background:{C_DOWN}"></span><b>blue</b> bars lowered them. Bar length and the '
    'number show how many cases each input added or removed.</div>',
    unsafe_allow_html=True,
)

c1, c2 = st.columns([1.15, 1], gap="large")
with c1:
    st.markdown('<div class="chart-h">Influence of each input variable</div>'
                '<div class="chart-s">Sorted from strongest upward to strongest downward effect</div>',
                unsafe_allow_html=True)
    feat_df = pd.DataFrame({
        "Factor": [CHART_LABELS.get(f, f) for f in SEQUENCE_FEATURES],
        "contribution": result["feature_contrib"],
    }).sort_values("contribution", ascending=False)
    st.altair_chart(contribution_chart(feat_df, "Factor", list(feat_df["Factor"]), horizontal=True),
                    width="stretch")
with c2:
    st.markdown('<div class="chart-h">Influence of each past month</div>'
                '<div class="chart-s">Oldest month on the left, most recent on the right</div>',
                unsafe_allow_html=True)
    rows = []
    for months_ago, contrib in result["month_contrib"]:
        r = window_df.iloc[SEQUENCE_LENGTH - months_ago]
        rows.append({"Month": month_label(r["year"], r["month"]), "months_ago": months_ago, "contribution": contrib})
    month_df = pd.DataFrame(rows).sort_values("months_ago", ascending=False)
    st.altair_chart(contribution_chart(month_df, "Month", list(month_df["Month"]), horizontal=False),
                    width="stretch")

with st.expander("View attribution values as a table", icon=":material/list_alt:"):
    t1, t2 = st.columns(2)
    t1.dataframe(feat_df.rename(columns={"contribution": "Change in predicted cases"}).round(0),
                 hide_index=True, width="stretch")
    t2.dataframe(month_df[["Month", "contribution"]].rename(columns={"contribution": "Change in predicted cases"}).round(0),
                 hide_index=True, width="stretch")

st.markdown(FOOTER, unsafe_allow_html=True)
