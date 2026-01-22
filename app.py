import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -----------------------------
# Load trained model
# -----------------------------
model = pickle.load(open("heart_model.pkl", "rb"))

# Feature columns (MUST match training)
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak',
    'slope', 'ca', 'thal'
]

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction System")
st.markdown("Predict the likelihood of heart disease using a trained ML model.")

st.divider()

# -----------------------------
# User Input UI
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=45)
    sex = st.selectbox("Sex", ["Female", "Male"])
    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3],
        format_func=lambda x: f"Type {x}"
    )
    trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        min_value=80, max_value=200, value=120
    )
    chol = st.number_input(
        "Serum Cholesterol (mg/dl)",
        min_value=100, max_value=600, value=200
    )
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])

with col2:
    restecg = st.selectbox("Resting ECG Result", [0, 1, 2])
    thalach = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=60, max_value=220, value=150
    )
    exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
    oldpeak = st.slider(
        "Oldpeak (ST depression)",
        min_value=0.0, max_value=6.0, value=1.0, step=0.1
    )
    slope = st.selectbox("Slope of Peak Exercise ST Segment", [0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (0–3)", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia", [1, 2, 3])

# -----------------------------
# Convert categorical text to numeric
# -----------------------------
sex = 1 if sex == "Male" else 0
fbs = 1 if fbs == "Yes" else 0
exang = 1 if exang == "Yes" else 0

# -----------------------------
# Prediction
# -----------------------------
st.divider()

if st.button("🔍 Predict Heart Disease"):
    input_data = pd.DataFrame(
        [[age, sex, cp, trestbps, chol, fbs,
          restecg, thalach, exang, oldpeak,
          slope, ca, thal]],
        columns=columns
    )

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error("⚠️ **Heart Disease Detected**")
        st.write(f"**Risk Probability:** {probability[0][1]*100:.2f}%")
    else:
        st.success("✅ **No Heart Disease Detected**")
        st.write(f"**Healthy Probability:** {probability[0][0]*100:.2f}%")
