"""
app.py  ·  Mining Incident Severity Predictor
----------------------------------------------
Streamlit interface for HSE professionals to assess real-time
incident escalation risk (LTI probability).

Author: Mukesh Kumar
Run:    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Allow imports from /src when running from /app
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mining Incident Severity Predictor",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"

# ── Load model (cached) ────────────────────────────────────────────────────────
# ── Load model (cached) ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_model():
    from xgboost import XGBClassifier
    model_json = MODELS_DIR / "xgboost_model.json"
    model_pkl  = MODELS_DIR / "xgboost_model.pkl"
    clf = XGBClassifier()
    if model_json.exists():
        clf.load_model(str(model_json))
    elif model_pkl.exists():
        # Legacy fallback – warns user to retrain
        import warnings
        warnings.warn(
            "Loading from xgboost_model.pkl (old format). Re-run train.py.",
            UserWarning,
        )
        clf = joblib.load(model_pkl)
    else:
        st.error("Model not found. Run  python src/train.py  first.")
        st.stop()
    return clf

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #1C2B4A 0%, #2D4A7A 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { font-size: 2rem; margin: 0; }
    .main-header p  { opacity: 0.85; margin: 0.5rem 0 0; }

    .metric-card {
        background: white;
        border-left: 5px solid #E84040;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
    }
    .risk-high   { border-left-color: #E84040 !important; }
    .risk-medium { border-left-color: #F5A623 !important; }
    .risk-low    { border-left-color: #27AE60 !important; }

    .stButton > button {
        background: #E84040;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.87; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⛏️ Mining Incident Severity Predictor</h1>
    <p>HSE Decision Support · Powered by XGBoost + SHAP Explainability</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar: About ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
This tool predicts the **probability** that a reported mining
incident or near-miss will escalate to a **Lost Time Injury (LTI)**
or recordable case.

**Model:** XGBoost (TimeSeriesSplit CV)  
**Dataset:** MSHA Accidents & Injuries  
**Purpose:** Real-time HSE risk triage

---
**Risk Levels**
- 🔴 **High** ≥ 65% probability
- 🟡 **Medium** 35–65%
- 🟢 **Low** < 35%

---
*Built by Mukesh Kumar — HSE + Data Science*
""")

# ── Input form ─────────────────────────────────────────────────────────────────
st.markdown("### 📋 Incident Details")

col1, col2, col3 = st.columns(3)

INCIDENT_TYPES = [
    "HANDLING OF MATERIALS", "SLIP OR FALL OF PERSON", "POWERED HAULAGE",
    "MACHINERY", "FALL OF ROOF OR BACK", "ELECTRICAL", "EXPLOSION", "FIRE", "OTHER",
]
COMMODITIES  = ["COAL", "METAL", "NONMETAL", "STONE", "SAND AND GRAVEL"]
MINE_TYPES   = ["UNDERGROUND", "SURFACE", "STRIP", "AUGER", "DREDGE"]
SHIFTS       = ["DAY", "AFTERNOON", "NIGHT"]
BODY_PARTS   = ["BACK", "HAND", "FINGER", "KNEE", "HEAD", "EYE", "FOOT", "ARM", "SHOULDER"]
NATURES      = ["STRAIN/SPRAIN", "LACERATION", "FRACTURE", "CONTUSION", "BURN", "AMPUTATION"]
CLASSES      = ["MINING", "MAINTENANCE", "TRANSPORTATION", "PREPARATION", "OFFICE/CLERICAL"]

with col1:
    incident_type   = st.selectbox("Incident Type",         INCIDENT_TYPES)
    commodity       = st.selectbox("Commodity (Mine)",      COMMODITIES)
    mine_type       = st.selectbox("Mine Type",             MINE_TYPES)

with col2:
    classification  = st.selectbox("Work Classification",   CLASSES)
    body_part       = st.selectbox("Body Part Affected",    BODY_PARTS)
    nature_of_injury= st.selectbox("Nature of Injury",      NATURES)

with col3:
    shift           = st.selectbox("Shift",                 SHIFTS)
    exp_total       = st.number_input("Total Experience (yrs)", 0, 45, 3)
    exp_mine        = st.number_input("Experience at Mine (yrs)", 0, int(exp_total) or 1, 1)
    hour_of_day     = st.slider("Hour of Accident (24h)",   0, 23, 14)
    accident_date   = st.date_input("Accident Date")

# ── Build input row ────────────────────────────────────────────────────────────
def build_input_df() -> pd.DataFrame:
    from feature_engineering import (
        encode_categoricals, create_experience_bucket,
        create_shift_features, ALL_FEATURES
    )

    row = {
        "ACCIDENT_DT":            pd.Timestamp(accident_date),
        "INCIDENT_TYPE":          incident_type,
        "COMMODITY":              commodity,
        "MINE_TYPE":              mine_type,
        "CLASSIFICATION":         classification,
        "SHIFT":                  shift,
        "EXPERIENCE_TOTAL_YRS":   float(exp_total),
        "EXPERIENCE_AT_MINE_YRS": float(exp_mine),
        "HOUR_OF_DAY":            float(hour_of_day),
        # DAYS_LOST removed — it was causing target leakage (see feature_engineering.py)
        "BODY_PART":              body_part,
        "NATURE_OF_INJURY":       nature_of_injury,
    }
    df = pd.DataFrame([row])

    # Temporal features
    df["YEAR"]        = pd.to_datetime(df["ACCIDENT_DT"]).dt.year
    df["MONTH"]       = pd.to_datetime(df["ACCIDENT_DT"]).dt.month
    df["DAY_OF_WEEK"] = pd.to_datetime(df["ACCIDENT_DT"]).dt.dayofweek
    df["IS_WEEKEND"]  = (df["DAY_OF_WEEK"] >= 5).astype(int)

    df = create_experience_bucket(df)
    df = create_shift_features(df)
    df, _ = encode_categoricals(df, fit=False)

    # Ensure all features present and ordered
    feat_cols = [c for c in ALL_FEATURES if c in df.columns]
    return df[feat_cols]

# ── Prediction ─────────────────────────────────────────────────────────────────
st.markdown("---")
predict_col, _ = st.columns([1, 2])

with predict_col:
    predict_btn = st.button("🔍 Predict Incident Severity")

if predict_btn:
    try:
        model = load_model()
        X_input = build_input_df()
        prob    = model.predict_proba(X_input)[0, 1]
        pct     = prob * 100

        # ── Risk level ─────────────────────────────────────────────────────────
        if prob >= 0.65:
            risk_label = "🔴 HIGH RISK"
            risk_class = "risk-high"
            risk_advice = "Immediate intervention required. Stop work if unsafe. Full incident investigation mandatory."
        elif prob >= 0.35:
            risk_label = "🟡 MEDIUM RISK"
            risk_class = "risk-medium"
            risk_advice = "Escalate to site HSE officer. Review controls and document near-miss."
        else:
            risk_label = "🟢 LOW RISK"
            risk_class = "risk-low"
            risk_advice = "Log incident. Monitor worker. Review at next safety meeting."

        st.markdown("### 📊 Prediction Result")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.markdown(f"""
<div class="metric-card {risk_class}">
    <h2 style="margin:0;color:#1C2B4A">{risk_label}</h2>
    <h1 style="margin:0.25rem 0;color:#E84040;font-size:2.5rem">{pct:.1f}%</h1>
    <p style="margin:0;color:#555">LTI Escalation Probability</p>
</div>
""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="metric-card">
    <b>Recommended Action</b><br>
    <span style="color:#333">{risk_advice}</span>
</div>
""", unsafe_allow_html=True)

        with res_col2:
            # Gauge chart
            fig, ax = plt.subplots(figsize=(3.5, 3.5), subplot_kw=dict(polar=True))
            theta = np.linspace(0, np.pi, 200)

            ax.bar(np.pi - np.pi * prob, np.pi * prob,
                   bottom=0, width=np.pi * prob,
                   color="#E84040", alpha=0.0)

            # Background arc
            ax.plot(theta, [1]*200, color="#E0E0E0", lw=12)
            # Filled arc
            fill_theta = np.linspace(0, np.pi * prob, 200)
            fill_color = "#27AE60" if prob < 0.35 else ("#F5A623" if prob < 0.65 else "#E84040")
            ax.plot(fill_theta, [1]*200, color=fill_color, lw=12)

            ax.set_ylim(0, 1.4)
            ax.set_theta_zero_location("W")
            ax.set_theta_direction(1)
            ax.axis("off")
            ax.text(np.pi/2, 0.0, f"{pct:.1f}%", ha="center", va="center",
                    fontsize=22, fontweight="bold", color=fill_color)
            ax.text(np.pi/2, -0.35, "LTI Probability", ha="center", va="center",
                    fontsize=9, color="#666")
            fig.patch.set_facecolor("white")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # ── SHAP explanation ───────────────────────────────────────────────────
        st.markdown("### 🔬 SHAP Explainability — Why this prediction?")
        with st.spinner("Computing SHAP values …"):
            # XGBoost 2.x re-encodes base_score as '[5E-1]' every time save_config()
            # is called, so patching load_config doesn't stick. Monkey-patch save_config
            # so SHAP always receives a parseable float string.
            import json as _json
            booster = model.get_booster()
            _orig_sc = booster.save_config
            def _fixed_sc():
                cfg = _json.loads(_orig_sc())
                bs  = cfg["learner"]["learner_model_param"]["base_score"]
                if bs.startswith("[") and bs.endswith("]"):
                    cfg["learner"]["learner_model_param"]["base_score"] = str(float(bs[1:-1]))
                return _json.dumps(cfg)
            booster.save_config = _fixed_sc
            explainer   = shap.TreeExplainer(booster)
            shap_values = explainer.shap_values(X_input)  # shape: (1, n_features)
            sv          = shap_values[0]       # 1-D array for the single input row
            feat_names  = X_input.columns.tolist()

            df_shap = pd.DataFrame({
                "Feature": feat_names,
                "SHAP Value": sv,
                "Abs": np.abs(sv),
            }).sort_values("Abs", ascending=False).head(10)

            fig2, ax2 = plt.subplots(figsize=(8, 4))
            colors = ["#E84040" if v > 0 else "#27AE60" for v in df_shap["SHAP Value"]]
            ax2.barh(df_shap["Feature"][::-1], df_shap["SHAP Value"][::-1],
                     color=colors[::-1], edgecolor="white")
            ax2.axvline(0, color="#333", lw=0.8)
            ax2.set_xlabel("SHAP Value (impact on LTI probability)", fontsize=10)
            ax2.set_title("Feature Contributions (red = increases risk, green = decreases risk)",
                          fontsize=10, fontweight="bold")
            ax2.set_facecolor("#F7F8FA")
            fig2.patch.set_facecolor("white")
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close()

            st.markdown("""
**How to read this chart:**  
- **Red bars** push the prediction toward LTI (increase risk).  
- **Green bars** push the prediction toward non-serious (decrease risk).  
- Bar length = magnitude of influence on this specific prediction.
""")

    except FileNotFoundError:
        st.error("⚠️ Model not found. Please run `python src/train.py` first to train the model.")
    except Exception as e:
        st.error(f"Prediction error: {e}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#888;font-size:0.8rem">
    Mining Incident Severity Predictor · Built by <b>Mukesh Kumar</b> · HSE + Data Science Portfolio
</div>
""", unsafe_allow_html=True)
