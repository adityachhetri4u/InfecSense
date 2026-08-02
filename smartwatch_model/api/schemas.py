"""
Pydantic schemas for the Smartwatch ML Research project API.
"""
from pydantic import BaseModel, Field

class HealthDataInput(BaseModel):
    # Core physiological signals
    heart_rate: float = Field(..., description="Heart Rate in BPM", ge=30, le=200)
    spo2: float = Field(..., description="Blood Oxygen Level in %", ge=70, le=100)
    step_count: int = Field(..., description="Daily Step Count", ge=0, le=50000)
    sleep_duration: float = Field(..., description="Sleep Duration in hours", ge=0, le=24)
    stress_level: str = Field(..., description="Categorical Stress Level (Low, Medium, High, None)")
    
    # Optional flags or encoded values usually derived from rules, but API could compute them
    # For a real deployment, the API would take raw inputs and compute the engineered features.
    
    class Config:
        schema_extra = {
            "example": {
                "heart_rate": 85,
                "spo2": 95,
                "step_count": 3000,
                "sleep_duration": 5.5,
                "stress_level": "High"
            }
        }

class PredictionOutput(BaseModel):
    risk_probability: float = Field(..., description="Probability of high risk / anomaly")
    risk_class: int = Field(..., description="Binary class (0=Normal, 1=High Risk)")
    warning_flags: list[str] = Field(..., description="Specific thresholds crossed")
