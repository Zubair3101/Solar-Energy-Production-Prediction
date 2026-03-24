import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("solar_energy_model.pkl")

# Optional (if you saved median)
# median_val = joblib.load("median.pkl")

st.set_page_config(page_title="Solar Energy Predictor", layout="wide")

# -----------------------------
# TITLE
# -----------------------------
st.title("☀️ Solar Energy Production Predictor")
st.markdown("### Predict Annual Solar Energy Output (kWh)")
st.markdown("---")

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("🔧 Input Parameters")

# Numerical Inputs
pv_size = st.sidebar.number_input("PV System Size (kWac)", min_value=0.0, value=50.0)
storage_size = st.sidebar.number_input("Storage Size (kWac)", min_value=0.0, value=10.0)
num_projects = st.sidebar.number_input("Number of Projects", min_value=1, value=1)

year = st.sidebar.number_input("Year", min_value=2000, max_value=2035, value=2022)
month = st.sidebar.selectbox("Month", list(range(1, 13)))

# Dropdowns (better UX)
developers = ["SolarCity", "Vivint Solar", "Sunrun", "Tesla Energy", "Other"]
utilities = ["PG&E", "SCE", "SDG&E", "Other"]
metering_methods = ["Net Metering", "Feed-in Tariff", "Other"]

developer = st.sidebar.selectbox("Developer", developers)
utility = st.sidebar.selectbox("Utility", utilities)
metering = st.sidebar.selectbox("Metering Method", metering_methods)

# Keep simple (optional advanced fields hidden)
with st.sidebar.expander("Advanced Location Inputs"):
    city = st.text_input("City/Town")
    county = st.text_input("County")
    zip_code = st.text_input("Zip")
    division = st.text_input("Division")
    substation = st.text_input("Substation")

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
storage_ratio = storage_size / (pv_size + 1)
large_system = int(pv_size > 50)  # replace with median if saved

# -----------------------------
# DATAFRAME
# -----------------------------
input_df = pd.DataFrame({
    "Utility": [utility],
    "City/Town": [city],
    "County": [county],
    "Zip": [zip_code],
    "Division": [division],
    "Substation": [substation],
    "Developer": [developer],
    "Metering Method": [metering],
    "PV System Size (kWac)": [pv_size],
    "Energy Storage System Size (kWac)": [storage_size],
    "Number of Projects": [num_projects],
    "year": [year],
    "month": [month],
    "storage_ratio": [storage_ratio],
    "large_system": [large_system]
})

# -----------------------------
# MAIN PANEL
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Input Summary")
    st.write(input_df)

with col2:
    st.subheader("⚡ Prediction")

    if st.button("Predict Energy Output"):

        prediction = model.predict(input_df)[0]

        st.success(f"### 🔋 {prediction:,.2f} kWh")

        # Insight message
        if prediction < 10000:
            st.info("Small-scale solar installation 🌱")
        elif prediction < 100000:
            st.info("Medium-scale solar installation ⚡")
        else:
            st.info("Large-scale solar installation 🏭")

# -----------------------------
# OPTIONAL FEATURE IMPORTANCE
# -----------------------------
st.markdown("---")
st.subheader("📈 Model Insights")

try:
    best_model = model
    importances = best_model.named_steps["regressor"].feature_importances_
    feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(10)

    st.bar_chart(importance_df.set_index("Feature"))

except:
    st.write("Feature importance not available.")