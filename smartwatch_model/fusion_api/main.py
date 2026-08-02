"""
Main FastAPI application for the Multimodal Integration Layer.
Acts as the central orchestrator combining Wearables, Imaging, and NLP Models.
"""

import sys
import os
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from fusion_api.schemas import MultimodalPatientPayload, PreventionStrategyOutput
from fusion_api.fusion_logic import compute_late_fusion_score
from fusion_api.genai_assistant import generate_health_strategy

# Import the wearable preprocessor from the main API
try:
    from api.app import preprocess_input as wearable_preprocessor
    from src.utils import MODELS_DIR
except ImportError:
    pass

app = FastAPI(
    title="Multimodal InfecSense Aggregator API",
    description="Fuses Wearable, Medical Imaging, and Clinical Notes for early disease detection.",
    version="1.0.0"
)

# Global model cache for the wearable model
wearable_model = None
expected_features = []

@app.on_event("startup")
async def startup_event():
    """Load the wearable XGBoost model into memory."""
    global wearable_model, expected_features
    try:
        model_path = os.path.join(MODELS_DIR, "final_xgboost_model.joblib")
        meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
        wearable_model = joblib.load(model_path)
        with open(meta_path, 'r') as f:
            meta = json.load(f)
            expected_features = meta.get('features', [])
    except Exception as e:
        print(f"Warning: Could not load wearable model. Ensure Phase 18 is complete. Error: {e}")

def get_wearable_probability(data):
    """Run the wearable XGBoost model on incoming smartwatch data."""
    if not data or not wearable_model:
        return None, []
        
    # Reuse the preprocessing pipeline from api/app.py
    df_processed = wearable_preprocessor(data)
    X = df_processed[expected_features].values
    prob = wearable_model.predict_proba(X)[0][1]
    
    # Generate anomalies/warning flags
    flags = []
    if data.heart_rate > 90: flags.append("Elevated Heart Rate")
    if data.spo2 < 95: flags.append("Low Blood Oxygen")
    
    return float(prob), flags

@app.post("/fuse", response_model=PreventionStrategyOutput)
async def fuse_multimodal_data(payload: MultimodalPatientPayload):
    """
    Central API endpoint that receives data from any combination of the three modalities.
    It orchestrates Late Fusion and generates a GenAI prevention strategy.
    """
    # 1. Process Wearable Data (Our Model)
    wearable_prob, wearable_flags = get_wearable_probability(payload.wearable_data)
    
    # 2. Process Imaging Data (Friend's Model - Simulated via direct probability ingestion)
    # In a real microservice architecture, this API would make an HTTP call to the Imaging API.
    # For now, we assume the frontend sent us the already-processed imaging probability.
    imaging_prob = None
    imaging_conds = {}
    if payload.imaging_data:
        # Take the maximum probability across detected conditions (e.g. Pneumonia)
        imaging_prob = max(payload.imaging_data.predicted_conditions.values())
        imaging_conds = payload.imaging_data.predicted_conditions
        
    # 3. Process Clinical Notes Data (Friend's Model - Simulated)
    notes_prob = None
    symptoms = []
    if payload.clinical_notes:
        notes_prob = payload.clinical_notes.nlp_risk_score
        symptoms = payload.clinical_notes.extracted_symptoms
        
    # 4. Late Fusion
    fusion_result = compute_late_fusion_score(wearable_prob, imaging_prob, notes_prob)
    
    if fusion_result['fused_score'] == 0.0 and not fusion_result['active_modalities']:
        raise HTTPException(status_code=400, detail="No valid modality data provided for fusion.")
        
    # 5. Generative AI Health Assistant Translation
    genai_message = generate_health_strategy(
        patient_id=payload.patient_id,
        fused_score=fusion_result['fused_score'],
        risk_level=fusion_result['risk_level'],
        symptoms=symptoms,
        imaging_conditions=imaging_conds,
        wearable_anomalies=wearable_flags
    )
    
    return PreventionStrategyOutput(
        patient_id=payload.patient_id,
        fused_risk_score=fusion_result['fused_score'],
        risk_level=fusion_result['risk_level'],
        active_modalities=fusion_result['active_modalities'],
        ai_health_assistant_message=genai_message
    )
