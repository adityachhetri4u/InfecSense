"""
Generative AI Health Assistant Module.
Translates fused multimodal risk scores and specific medical context 
into personalized prevention strategies.
"""

def generate_health_strategy(patient_id: str, 
                             fused_score: float, 
                             risk_level: str, 
                             symptoms: list, 
                             imaging_conditions: dict, 
                             wearable_anomalies: list) -> str:
    """
    In a production environment, this function calls an LLM (e.g. GPT-4o, Med-PaLM)
    with a structured System Prompt containing the parameters below.
    
    For this implementation, we simulate the GenAI response using deterministic 
    templates based on the risk level to demonstrate the architectural flow.
    """
    
    # Simulate LLM Prompt Construction (for the research paper documentation)
    prompt = f"""
    SYSTEM: You are a Proactive Infectious Disease Health Assistant.
    Provide a personalized prevention strategy based on the following patient profile.
    
    PATIENT ID: {patient_id}
    FUSED RISK LEVEL: {risk_level} ({fused_score:.2f})
    REPORTED SYMPTOMS: {', '.join(symptoms) if symptoms else 'None'}
    IMAGING FINDINGS: {imaging_conditions if imaging_conditions else 'None'}
    WEARABLE ANOMALIES: {', '.join(wearable_anomalies) if wearable_anomalies else 'None'}
    
    OUTPUT FORMAT: Return a short, empathetic paragraph with 2-3 bullet points 
    covering lifestyle adjustments, isolation guidance, or clinician referral.
    """
    
    # Simulated LLM Output
    if risk_level == "Critical":
        response = (
            f"Based on your multimodal health profile, your infection risk is currently Critical ({fused_score:.2f}). "
            f"The combination of your symptoms ({', '.join(symptoms[:2]) if symptoms else 'reported issues'}) "
            f"and wearable metrics requires immediate attention.\n\n"
            f"• Please isolate yourself immediately to prevent potential spread.\n"
            f"• Contact your primary care physician or visit an urgent care center within the next 12 hours.\n"
            f"• Continue to wear your smartwatch to monitor your blood oxygen levels."
        )
    elif risk_level == "High":
        response = (
            f"Your health data indicates a High risk of infection ({fused_score:.2f}). "
            f"Your wearable sensors detected anomalies ({', '.join(wearable_anomalies[:1]) if wearable_anomalies else 'physiological stress'}).\n\n"
            f"• Schedule a telehealth appointment with a clinician for an early assessment.\n"
            f"• Prioritize rest and hydration; avoid strenuous activities.\n"
            f"• Consider wearing a mask and minimizing contact with vulnerable individuals."
        )
    elif risk_level == "Moderate":
        response = (
            f"Your health data shows a Moderate infection risk ({fused_score:.2f}). "
            f"We are tracking some early warning signs.\n\n"
            f"• Ensure you are getting at least 7-8 hours of sleep to support your immune system.\n"
            f"• Monitor for the development of any specific symptoms like fever or cough.\n"
            f"• Review your vaccination schedule to ensure you are up to date."
        )
    else:
        response = (
            f"Great news! Your multimodal health profile indicates a Low risk of infection ({fused_score:.2f}).\n\n"
            f"• Maintain your current healthy lifestyle and activity levels.\n"
            f"• Continue wearing your smartwatch for proactive baseline monitoring."
        )
        
    return response
