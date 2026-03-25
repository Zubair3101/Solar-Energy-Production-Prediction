import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("solar_energy_model.pkl")

st.set_page_config(page_title="Solar Energy Production Predictor", page_icon="☀️", layout="centered")

st.title("☀️ Solar Energy Production Predictor")
st.markdown("Fill in the details below to predict the **Estimated Annual PV Energy Production (kWh)**.")

st.header("📋 Project Details")

col1, col2 = st.columns(2)

with col1:
    zip_code = st.number_input("Zip", min_value=10000, max_value=99999, value=11001)
    utility = st.selectbox("Utility", ["Con Ed", "PSEGLI", "O&R", "Central Hudson", "National Grid", "NYSEG", "RGE"])
    developer = st.text_input("Developer", value="Vivint Solar")
    metering_method = st.selectbox("Metering Method", ["NM", "CDG", "RC", "RNM", "FIT", "RFP"])

with col2:
    pv_system_size = st.number_input("PV System Size (kWac)", min_value=0.0, value=5.0, step=0.1)
    energy_storage_size = st.number_input("Energy Storage System Size (kWac)", min_value=0.0, value=0.0, step=0.1)
    year = st.number_input("Year (Interconnection)", min_value=2000, max_value=2030, value=2022)
    month = st.number_input("Month (Interconnection)", min_value=1, max_value=12, value=6)

# Engineered features
storage_ratio = energy_storage_size / (pv_system_size + 1)

median_pv_size = 5.0  # approximate median from training data
large_system = int(pv_system_size > median_pv_size)

input_data = pd.DataFrame({
    "Zip": [zip_code],
    "Utility": [utility],
    "Metering Method": [metering_method],
    "Developer": [developer],
    "PV System Size (kWac)": [pv_system_size],
    "Energy Storage System Size (kWac)": [energy_storage_size],
    "year": [year],
    "month": [month],
    "storage_ratio": [storage_ratio],
    "large_system": [large_system]
})

st.markdown("---")

if st.button("⚡ Predict Energy Production"):
    try:
        prediction = model.predict(input_data)[0]
        st.success(f"### 🌞 Estimated Annual PV Energy Production: **{prediction:,.2f} kWh**")
        st.info(f"Equivalent to approximately **{prediction/1000:,.2f} MWh** per year.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("Model: Random Forest Regressor | Solar Energy Prediction Project")