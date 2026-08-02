"""
Script to test the deployed FastAPI endpoint.
"""
import requests
import json

def test_api():
    url = "http://localhost:8000/predict"
    
    # Example 1: High Risk Person (Fever/Infection indicators)
    high_risk_data = {
        "heart_rate": 110.0,
        "spo2": 92.0,
        "step_count": 1200,
        "sleep_duration": 4.5,
        "stress_level": "High"
    }
    
    # Example 2: Normal/Healthy Person
    healthy_data = {
        "heart_rate": 72.0,
        "spo2": 99.0,
        "step_count": 8500,
        "sleep_duration": 7.5,
        "stress_level": "Low"
    }
    
    print("--- Testing High Risk Patient ---")
    try:
        response = requests.post(url, json=high_risk_data)
        if response.status_code == 200:
            print(json.dumps(response.json(), indent=2))
        else:
            print(f"Error {response.status_code}: {response.text}")
    except requests.exceptions.ConnectionError:
        print("API not running. Please start it with: uvicorn api.app:app --reload")
        return
        
    print("\n--- Testing Healthy Patient ---")
    response = requests.post(url, json=healthy_data)
    if response.status_code == 200:
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"Error {response.status_code}: {response.text}")

if __name__ == "__main__":
    test_api()
