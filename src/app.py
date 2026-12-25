import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

st.set_page_config(
    page_title="THERMOSENSE UAE",
    page_icon="🌡️",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("models/thermosense_functional.keras")
    scaler = joblib.load("models/thermosense_scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

st.title("🌡️ THERMOSENSE UAE")
st.subheader("Intelligent Building Cooling Load Prediction & Energy Analytics")
st.info(
    "**Note on Data:** This application is a **UAE-inspired** educational project trained on the "
    "public **UCI Energy Efficiency Dataset** (simulated standard building configurations). "
    "It is not calibrated to real-time UAE weather telemetry."
)

st.markdown("### Building Input Parameters")
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📐 Branch A: Building Geometry")
    rel_compactness = st.slider("Relative Compactness", 0.62, 0.98, 0.76, step=0.01)
    surface_area = st.slider("Surface Area (m²)", 514.5, 808.5, 661.5, step=0.5)
    wall_area = st.slider("Wall Area (m²)", 245.0, 416.5, 318.5, step=0.5)
    roof_area = st.slider("Roof Area (m²)", 110.25, 220.5, 176.5, step=0.25)
    overall_height = st.selectbox("Overall Height (m)", [3.5, 7.0], index=1)

with col2:
    st.markdown("#### 🪟 Branch B: Envelope & Orientation")
    orientation = st.selectbox(
        "Orientation",
        options=[2, 3, 4, 5],
        format_func=lambda x: {2: "North (2)", 3: "East (3)", 4: "South (4)", 5: "West (5)"}[x]
    )
    glazing_area = st.selectbox("Glazing Area (ratio of floor area)", [0.0, 0.10, 0.25, 0.40], index=2)
    glazing_dist = st.selectbox(
        "Glazing Area Distribution",
        options=[0, 1, 2, 3, 4, 5],
        format_func=lambda x: {
            0: "None (0)", 1: "Uniform (1)", 2: "North (2)",
            3: "East (3)", 4: "South (4)", 5: "West (5)"
        }[x],
        index=1
    )

if st.button("🔮 Predict Cooling Load", type="primary"):
    input_df = pd.DataFrame([[
        rel_compactness, surface_area, wall_area, roof_area, overall_height,
        orientation, glazing_area, glazing_dist
    ]], columns=[
        "Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
        "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Distribution"
    ])

    input_scaled = scaler.transform(input_df)
    geo_input = input_scaled[:, :5]
    env_input = input_scaled[:, 5:]

    prediction = model.predict([geo_input, env_input], verbose=0)[0][0]

    st.success(f"### Predicted Cooling Load: **{prediction:.2f} kWh/m²**")
    st.caption(
        "Model: 2-Branch Keras Functional API | Unseen Test MAE: 1.24 kWh/m² | Test RMSE: 1.60 kWh/m²"
    )
