from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ===============================
# PATH SETUP
# ===============================
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "huber_model.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")
feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")
residual_std = joblib.load(BASE_DIR / "residual_std.pkl")

# ===============================
# CONSTANTS
# ===============================
AC_MIN = 0
AC_MAX = 2680  # inverter rating

# ===============================
# FASTAPI APP
# ===============================
app = FastAPI(
    title="Solar PV AC Power Prediction API",
    description="Huber Regression with 95% Confidence Interval",
    version="1.1"
)

# ===============================
# INPUT SCHEMA
# ===============================
class PVInput(BaseModel):
    Irradiance_Wm2: float
    T1_C: float
    T2_C: float
    T3_C: float
    T4_C: float
    T5_C: float
    T6_C: float
    T7_C: float
    T8_C: float
    TA_C: float
    Humidity_pct: float
    V1_V: float
    V2_V: float
    V3_V: float
    V4_V: float
    V5_V: float
    V6_V: float
    V7_V: float
    V8_V: float
    PV_Current_A: float
    AC_Voltage_V: float
    AC_Current_A: float

# ===============================
# FEATURE NAME MAPPING
# ===============================
FEATURE_MAP = {
    "Irradiance_Wm2": "Irradiance (W/m²)",
    "T1_C": "T1 (°C)",
    "T2_C": "T2 (°C)",
    "T3_C": "T3 (°C)",
    "T4_C": "T4 (°C)",
    "T5_C": "T5 (°C)",
    "T6_C": "T6 (°C)",
    "T7_C": "T7 (°C)",
    "T8_C": "T8 (°C)",
    "TA_C": "TA (°C)",
    "Humidity_pct": "Humidity (%)",
    "V1_V": "V1 (V)",
    "V2_V": "V2 (V)",
    "V3_V": "V3 (V)",
    "V4_V": "V4 (V)",
    "V5_V": "V5 (V)",
    "V6_V": "V6 (V)",
    "V7_V": "V7 (V)",
    "V8_V": "V8 (V)",
    "PV_Current_A": "PV_Current (A)",
    "AC_Voltage_V": "AC Voltage (V)",
    "AC_Current_A": "AC Current (A)",
}

# ===============================
# HEALTH CHECK
# ===============================
@app.get("/")
def health_check():
    return {"status": "API is running successfully"}

# ===============================
# PREDICTION ENDPOINT
# ===============================
@app.post("/predict")
def predict_ac_power(input_data: PVInput):
    try:
        data = input_data.dict()

        # Convert API input → training feature names
        model_input = {
            FEATURE_MAP[k]: data[k]
            for k in FEATURE_MAP
        }

        # Create DataFrame with correct column order
        X = pd.DataFrame([model_input], columns=feature_columns)

        # Scale
        X_scaled = scaler.transform(X)

        # Predict
        prediction = model.predict(X_scaled)[0]

        # Confidence Interval (95%)
        ci_margin = 1.96 * residual_std
        lower_ci = prediction - ci_margin
        upper_ci = prediction + ci_margin

        # Physical constraints
        prediction = float(np.clip(prediction, AC_MIN, AC_MAX))
        lower_ci = float(np.clip(lower_ci, AC_MIN, AC_MAX))
        upper_ci = float(np.clip(upper_ci, AC_MIN, AC_MAX))

        return {
            "predicted_ac_power_watts": round(prediction, 2),
            "lower_95_ci": round(lower_ci, 2),
            "upper_95_ci": round(upper_ci, 2)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
