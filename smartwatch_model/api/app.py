"""
Phase 19: Deployment (FastAPI)
===============================
Serves the serialized XGBoost model via a REST API endpoint.
It includes a lightweight feature engineering pipeline to transform
raw user inputs into the format expected by the model.

Run: uvicorn api.app:app --reload
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from api.schemas import HealthDataInput, PredictionOutput
from src.utils import MODELS_DIR

# Global variables for model and metadata
model = None
metadata = None
expected_features = []

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and metadata on startup."""
    global model, metadata, expected_features
    
    model_path = os.path.join(MODELS_DIR, "final_xgboost_model.joblib")
    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        raise RuntimeError("Model or metadata not found. Run Phase 18 first.")
        
    model = joblib.load(model_path)
    with open(meta_path, 'r') as f:
        metadata = json.load(f)
        
    expected_features = metadata.get('features', [])
    print(f"Loaded XGBoost model trained on {metadata.get('train_date')}")
    yield
    print("Shutting down model API.")


app = FastAPI(
    title="Smartwatch Infectious Disease Risk API",
    description="Proactive risk detection from physiological smartwatch data.",
    version="1.0.0",
    lifespan=lifespan
)


def preprocess_input(data: HealthDataInput) -> pd.DataFrame:
    """Apply the same feature engineering logic as the training pipeline."""
    # 1. Base map
    df = pd.DataFrame([{
        'Heart Rate (BPM)': data.heart_rate,
        'Blood Oxygen Level (%)': data.spo2,
        'Step Count': data.step_count,
        'Sleep Duration (hours)': data.sleep_duration,
        'Stress Level': data.stress_level
    }])
    
    # 2. Encode Stress Level
    stress_map = {'None': 0, 'Low': 1, 'Medium': 2, 'High': 3}
    df['Stress Level'] = df['Stress Level'].map(stress_map).fillna(0).astype(int)
    
    # 3. Simple imputation for population medians (for missing API data context)
    # Using hardcoded medians from EDA for relative features
    pop_hr = 75
    pop_sleep = 7.0
    pop_spo2 = 98
    pop_activity = 6000
    
    df['Activity_Level_Encoded'] = np.where(df['Step Count'] < 3000, 1,
                                   np.where(df['Step Count'] < 7000, 2, 3))
    
    df['HR_Elevation'] = df['Heart Rate (BPM)'] - pop_hr
    df['High_HR_Flag'] = (df['Heart Rate (BPM)'] > 90).astype(int)
    df['HR_Zscore'] = (df['Heart Rate (BPM)'] - pop_hr) / 10 # Approx
    
    df['SpO2_Deficit'] = pop_spo2 - df['Blood Oxygen Level (%)']
    df['Low_SpO2_Flag'] = (df['Blood Oxygen Level (%)'] < 95).astype(int)
    
    df['Sleep_Deficit'] = pop_sleep - df['Sleep Duration (hours)']
    df['Low_Sleep_Flag'] = (df['Sleep Duration (hours)'] < 6.0).astype(int)
    df['Sleep_Zscore'] = (df['Sleep Duration (hours)'] - pop_sleep) / 1.5 # Approx
    
    df['Activity_Ratio'] = df['Step Count'] / pop_activity
    df['Low_Activity_Flag'] = (df['Step Count'] < 4000).astype(int)
    
    df['Stress_Index'] = df['Stress Level']
    df['High_Stress_Flag'] = (df['Stress Level'] >= 2).astype(int)
    
    df['HR_Stress_Interaction'] = df['Heart Rate (BPM)'] * df['Stress Level']
    df['Activity_Sleep_Ratio'] = df['Activity_Ratio'] / (df['Sleep Duration (hours)'] + 0.1)
    
    df['Combined_Zscore_Deviation'] = df['HR_Zscore'] - df['Sleep_Zscore']
    
    return df


@app.post("/predict", response_model=PredictionOutput)
async def predict_risk(data: HealthDataInput):
    """Predict infection risk based on smartwatch data."""
    try:
        # Preprocess
        df_processed = preprocess_input(data)
        
        # Ensure all expected features are present and in the exact order
        missing = [f for f in expected_features if f not in df_processed.columns]
        if missing:
            raise ValueError(f"Missing engineered features: {missing}")
            
        X = df_processed[expected_features].values
        
        # Predict
        prob = model.predict_proba(X)[0][1]
        pred_class = int(model.predict(X)[0])
        
        # Generate Warning Flags
        flags = []
        if data.heart_rate > 90: flags.append("Elevated Heart Rate")
        if data.spo2 < 95: flags.append("Low Blood Oxygen")
        if data.sleep_duration < 6.0: flags.append("Poor Sleep")
        if data.stress_level == "High": flags.append("High Stress")
        if data.step_count < 4000: flags.append("Low Activity")
        
        return PredictionOutput(
            risk_probability=float(prob),
            risk_class=pred_class,
            warning_flags=flags
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Simple API health check."""
    return {"status": "healthy", "model_loaded": model is not None}
