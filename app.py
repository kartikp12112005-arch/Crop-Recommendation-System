import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load trained models
svm = joblib.load("svm_model.pkl")
rf = joblib.load("rf_model.pkl")
knn = joblib.load("knn_model.pkl")
lr = joblib.load("linear_model.pkl")

# Load separate label encoders
rf_encoder = joblib.load("rf_encoder.pkl")
svm_encoder = joblib.load("svm_encoder.pkl")
lr_encoder = joblib.load("lr_encoder.pkl")

# Load scaler
scaler = joblib.load("scaler.pkl")

# Page setup
st.set_page_config(page_title="Crop Recommendation", page_icon="🌾", layout="wide")

# Header
st.markdown("<h1 style='text-align:center;'>🌾 Smart Crop Recommendation System</h1>", unsafe_allow_html=True)
st.info("✅ For best results, use **Random Forest**. ⚠ Avoid **Linear Regression** because it has very low accuracy.")

# Sidebar inputs
st.sidebar.title("⚙ Input Parameters")

algorithm = st.sidebar.selectbox(
    "Select ML Algorithm",
    ["Random Forest", "KNN", "SVM", "Linear Regression"]
)
N = st.sidebar.number_input("Nitrogen (N)", 0.0, 140.0, 50.0)
P = st.sidebar.number_input("Phosphorus (P)", 0.0, 145.0, 50.0)
K = st.sidebar.number_input("Potassium (K)", 0.0, 205.0, 50.0)
temp = st.sidebar.number_input("Temperature (°C)", 0.0, 43.67, 25.0)
hum = st.sidebar.number_input("Humidity (%)", 0.0, 99.98, 60.0)
ph = st.sidebar.number_input("Soil pH", 0.0, 9.93, 6.5)
rain = st.sidebar.number_input("Rainfall (mm)", 0.0, 298.56, 150.0)

# Display entered values
st.markdown("### 🌱 Entered Values")
col1, col2, col3 = st.columns(3)

col1.metric("Nitrogen", N)
col1.metric("Phosphorus", P)
col1.metric("Potassium", K)

col2.metric("Temperature", f"{temp} °C")
col2.metric("Humidity", f"{hum} %")
col2.metric("Soil pH", ph)

col3.metric("Rainfall", f"{rain} mm")
col3.metric("Model", algorithm)

st.markdown("---")

if st.button("🚜 Predict Best Crop", use_container_width=True):

    if N == 0 and P == 0 and K == 0 and temp == 0 and hum == 0 and ph == 0 and rain == 0:
        st.error("❌ Invalid input. Please enter real soil and climate values.")
    else:

        input_data = pd.DataFrame(
            [[N, P, K, temp, hum, ph, rain]],
            columns=["N","P","K","temperature","humidity","ph","rainfall"]
        )

        input_scaled = scaler.transform(input_data)

        # Random Forest
        if algorithm == "Random Forest":
            pred = rf.predict(input_data)[0]
            crop = rf_encoder.inverse_transform([int(pred)])[0]

        # KNN
        elif algorithm == "KNN":
            pred = knn.predict(input_scaled)[0]
            crop = pred

        # SVM
        elif algorithm == "SVM":
            pred = svm.predict(input_scaled)[0]
            crop = svm_encoder.inverse_transform([int(pred)])[0]

        # Linear Regression
        else:
            pred = lr.predict(input_scaled)[0]
            crop = lr_encoder.inverse_transform([int(round(pred))])[0]

        st.success(f"🌾 **Recommended Crop: {crop.upper()}**")
