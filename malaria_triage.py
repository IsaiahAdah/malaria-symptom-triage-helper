"""
malaria_triage.py

Malaria Symptom Triage Helper - Streamlit app.
Structured to mirror the GlycoAID (diabetes screening) project:
sidebar About + How to Use, patient input form, Predict button,
risk verdict banner, probability breakdown, feature-importance chart,
"Why This Prediction Was Made" explanation, and a data summary table.
"""

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from risk_calc import risk_band, build_explanation

st.set_page_config(page_title="MalariaCheck", page_icon="🩺", layout="wide")

import os
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(f"{MODEL_DIR}/malaria_risk_model.pkl")
feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.pkl")

encoders = {
    "AgeGroup": joblib.load(f"{MODEL_DIR}/le_age_group.pkl"),
    "Gender": joblib.load(f"{MODEL_DIR}/le_gender.pkl"),
    "PregnancyStatus": joblib.load(f"{MODEL_DIR}/le_pregnancy.pkl"),
    "State": joblib.load(f"{MODEL_DIR}/le_state.pkl"),
    "Fever": joblib.load(f"{MODEL_DIR}/le_fever.pkl"),
    "Chills": joblib.load(f"{MODEL_DIR}/le_chills.pkl"),
    "Headache": joblib.load(f"{MODEL_DIR}/le_headache.pkl"),
    "Vomiting": joblib.load(f"{MODEL_DIR}/le_vomiting.pkl"),
    "Fatigue": joblib.load(f"{MODEL_DIR}/le_fatigue.pkl"),
    "JointPain": joblib.load(f"{MODEL_DIR}/le_jointpain.pkl"),
    "Sweating": joblib.load(f"{MODEL_DIR}/le_sweating.pkl"),
}

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 🩺")
    st.markdown("## About MalariaCheck")
    st.write(
        "MalariaCheck is an AI-powered symptom triage tool designed to help "
        "community health workers and patients quickly assess malaria risk "
        "based on reported symptoms, and get a clear next-step recommendation."
    )
    st.markdown("---")
    st.markdown("### How to use:")
    st.write("1. Enter patient details and symptoms on the right.")
    st.write("2. Click **Assess Malaria Risk**.")
    st.write("3. Review the risk band and recommended action.")
    st.markdown("---")
    st.info(
        "This tool supports triage decisions and does not replace laboratory "
        "testing (e.g. RDT or microscopy) or professional medical diagnosis."
    )

# ---------- Header ----------
st.title("MalariaCheck")
st.subheader("Malaria Symptom Triage Helper | AI Healthcare Support")
st.markdown("---")

# ---------- Input Form ----------
st.markdown("## Patient Symptom Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age (years)", min_value=0, max_value=100, value=25)
    gender = st.selectbox("Gender", ["Male", "Female"])
    pregnancy = st.selectbox("Pregnant?", ["No", "Yes"]) if gender == "Female" else "No"
    state = st.selectbox("State/Region", sorted(encoders["State"].classes_))

with col2:
    fever = st.selectbox("Fever present?", ["Yes", "No"])
    fever_duration = st.number_input("Fever/Symptom duration (days)", min_value=0, max_value=21, value=2)
    chills = st.selectbox("Chills?", ["Yes", "No"])
    headache = st.selectbox("Headache?", ["Yes", "No"])

with col3:
    vomiting = st.selectbox("Vomiting?", ["Yes", "No"])
    fatigue = st.selectbox("Fatigue?", ["Yes", "No"])
    joint_pain = st.selectbox("Joint/body pain?", ["Yes", "No"])
    sweating = st.selectbox("Sweating episodes?", ["Yes", "No"])

age_group = (
    "Under 5" if age < 5 else
    "5-17" if age < 18 else
    "18-45" if age < 45 else
    "46-64" if age < 65 else "65+"
)

st.markdown("---")

if st.button("Assess Malaria Risk", type="primary"):
    inputs = {
        "Age": age,
        "AgeGroup": age_group,
        "Gender": gender,
        "PregnancyStatus": pregnancy,
        "State": state,
        "Fever": fever,
        "FeverDurationDays": fever_duration,
        "Chills": chills,
        "Headache": headache,
        "Vomiting": vomiting,
        "Fatigue": fatigue,
        "JointPain": joint_pain,
        "Sweating": sweating,
    }

    row = {}
    for col in feature_cols:
        if col.endswith("_enc"):
            base = col[:-4]
            row[col] = encoders[base].transform([inputs[base]])[0]
        else:
            row[col] = inputs[col]

    X = pd.DataFrame([row])[feature_cols]
    proba = model.predict_proba(X)[0][1]
    band, action = risk_band(proba)

    st.markdown("## Prediction Result")
    color = {"Urgent": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}[band]
    st.markdown(f"### {color} {band} Risk of Malaria")
    st.write(action)

    c1, c2 = st.columns(2)
    c1.metric("Malaria Risk Score", f"{proba*100:.1f}%")
    c2.metric("No Malaria Score", f"{(1-proba)*100:.1f}%")

    st.progress(float(proba))

    st.markdown("## Why This Prediction Was Made")
    for b in build_explanation(inputs):
        st.write(f"- {b}")

    st.markdown("## Feature Importance")
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    importances.plot(kind="bar", ax=ax, color="#4A9EDB")
    ax.set_ylabel("Importance")
    st.pyplot(fig)

    st.markdown("## Patient Data Summary")
    summary = pd.DataFrame({
        "Feature": list(inputs.keys()),
        "Value": list(inputs.values()),
    })
    st.table(summary)
