# 🌡️ THERMOSENSE UAE

**Intelligent Building Cooling Load Prediction & Energy Analytics**

🔗 **Live Demo:** [Open Streamlit App](https://thermosense-uae-kwj659v2xkznfqirbfbmqw.streamlit.app/)

## Overview
Buildings in the UAE face high cooling demands, particularly during summer months. **THERMOSENSE UAE** is a **UAE-inspired** Deep Learning web application built with **TensorFlow/Keras** and **Streamlit** to predict building cooling loads (kWh/m²) from physical building geometry and envelope characteristics.

This project was developed for **Programming for Data Analytics II (PDA2 / DAT 302)** at **Ajman University**, demonstrating both the **Keras Sequential API** and the **Keras Functional API**, along with weight initialization, regularization, early stopping, model evaluation, and deployment.

## Dataset
- **Source:** [UCI Energy Efficiency Dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency) (Tsanas & Xifara, 2012, CC BY 4.0)
- **Size:** 768 samples × 10 columns (0 missing values)
- **Target Variable:** `Cooling_Load` (kWh/m²) — `Heating_Load` is excluded from inputs to prevent data leakage.
- **Input Features (8):**
  - **Branch A — Building Geometry (5):** `Relative_Compactness`, `Surface_Area`, `Wall_Area`, `Roof_Area`, `Overall_Height`
  - **Branch B — Envelope & Orientation (3):** `Orientation`, `Glazing_Area`, `Glazing_Area_Distribution`
- **Note on Data:** The dataset contains simulated standard building configurations rather than real-time UAE weather telemetry. The application is a UAE-inspired educational project, not a UAE-calibrated energy model.

## Experiments & Results
Data was split into **70% Train (537) / 15% Validation (115) / 15% Test (116)** with `StandardScaler` fit **only** on the training set to prevent data leakage.

| Model | Architecture / Configuration | Test MAE (kWh/m²) | Test MSE | Test RMSE (kWh/m²) |
| :--- | :--- | :---: | :---: | :---: |
| **Exp 1: Baseline Sequential** | `64 → 32 → 1`, default `glorot_uniform`, ReLU | `2.1776` | `9.2691` | `3.0445` |
| **Exp 2: Improved Sequential** | `128 → 64 → 32 → 1`, `he_normal`, L2 (`0.001`), Dropout (`0.1`), EarlyStopping | `1.4591` | `3.4826` | `1.8662` |
| **Exp 3: Functional API (Winner)** | 2-branch (`Geometry 5→64→32` + `Envelope 3→32→16`) → `Concatenate` → `32 → 1` | **`1.2388`** | **`2.5720`** | **`1.6037`** |

- The winning **2-branch Functional API** model reduced average prediction error (**Test MAE**) by **~43%** compared to the baseline Sequential model.
- Training and validation loss curves stayed close together across all models with no significant overfitting.

## Saved Model Artifacts (`models/`)
- `thermosense_functional.keras` — Full model (architecture, weights, optimizer state, compile config)
- `thermosense_architecture.json` — Model architecture in JSON format
- `thermosense.weights.h5` — Model weights in HDF5 format
- `thermosense_scaler.pkl` — Fitted `StandardScaler` for leak-free inference

## Repository Structure
```text
THERMOSENSE-UAE/
├── models/
│   ├── thermosense_functional.keras
│   ├── thermosense_architecture.json
│   ├── thermosense.weights.h5
│   └── thermosense_scaler.pkl
├── src/
│   └── app.py
├── requirements.txt
├── .gitignore
└── README.md
