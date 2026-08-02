"""
Test script for the Multimodal Fusion API.
Simulates sending data from Wearables, Medical Imaging, and Clinical Notes simultaneously.
"""
import requests
import json

def test_multimodal_fusion():
    url = "http://localhost:8001/fuse"
    
    # Simulate a patient who has data across all three modalities
    payload = {
        "patient_id": "PT-9982",
        "wearable_data": {
            "heart_rate": 98.0,
            "spo2": 93.0,
            "step_count": 2100,
            "sleep_duration": 4.0,
            "stress_level": "High"
        },
        "imaging_data": {
            "image_id": "XRAY-4432",
            "predicted_conditions": {
                "Pneumonia": 0.88,
                "Consolidation": 0.45
            },
            "gradcam_available": True
        },
        "clinical_notes": {
            "patient_id": "PT-9982",
            "extracted_symptoms": ["persistent cough", "fever", "fatigue"],
            "nlp_risk_score": 0.75
        }
    }
    
    print("--- Sending Multimodal Data to Fusion API ---")
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            print("\nFusion API Response:")
            print(json.dumps(response.json(), indent=2))
        else:
            print(f"Error {response.status_code}: {response.text}")
    except requests.exceptions.ConnectionError:
        print("API not running. Please start it with: uvicorn fusion_api.main:app --port 8001 --reload")

if __name__ == "__main__":
    test_multimodal_fusion()
