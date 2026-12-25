import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Rain Prediction App",
    page_icon="🌧️",
    layout="centered"
)

# Load the saved Random Forest model
@st.cache_resource
def load_model():
    return joblib.load('rain_model.joblib')

model = load_model()

# App title and description
st.title("🌧️ Rain Prediction Assistant")
st.write("""
This interactive app uses a **Random Forest Classifier** trained on historical meteorological parameters
to predict whether it will rain tomorrow.
""")

# Create Sidebar / Input fields for features
st.sidebar.header("Input Weather Parameters")

temp = st.sidebar.slider("Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0, step=0.1)
humidity = st.sidebar.slider("Humidity (%)", min_value=0, max_value=100, value=50, step=1)
pressure = st.sidebar.slider("Pressure (hPa)", min_value=950.0, max_value=1050.0, value=1013.0, step=0.1)
wind_speed = st.sidebar.slider("Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=10.0, step=0.1)
cloud_cover = st.sidebar.slider("Cloud Cover (%)", min_value=0, max_value=100, value=40, step=1)

# Format inputs into a DataFrame matching our feature names
input_data = pd.DataFrame([{
    'Temperature_C': temp,
    'Humidity_pct': humidity,
    'Pressure_hPa': pressure,
    'WindSpeed_kmph': wind_speed,
    'CloudCover_pct': cloud_cover
}])

# Display the user input parameters
st.subheader("Your Meteorological Settings")
st.dataframe(input_data)

# Predict button
if st.button("Predict Rain Probability"):
    # Make prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    
    # Map probabilities to classes
    no_rain_prob = probabilities[0] * 100
    rain_prob = probabilities[1] * 100
    
    st.write("--- ")
    if prediction == 'Yes':
        st.error(f"🌧️ **Prediction: Yes, it is likely to rain!** (Probability: {rain_prob:.1f}%)")
    else:
        st.success(f"☀️ **Prediction: No rain expected.** (Probability: {no_rain_prob:.1f}%)")
        
    # Display confidence levels
    st.progress(int(rain_prob))
    st.caption(f"Confidence metrics -> Rain: {rain_prob:.1f}% | No Rain: {no_rain_prob:.1f}%")
