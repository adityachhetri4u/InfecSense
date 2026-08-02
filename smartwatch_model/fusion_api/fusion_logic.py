"""
Late Fusion Module for Multimodal Infectious Disease Detection.
Combines probabilities from diverse sources using a weighted heuristic or a meta-classifier.
"""

def compute_late_fusion_score(wearable_prob: float = None, 
                              imaging_prob: float = None, 
                              notes_prob: float = None) -> dict:
    """
    Computes a fused risk score based on available modalities.
    If a modality is missing, the weights are dynamically re-allocated.
    
    In a true research setting, these weights would be learned via a Meta-Classifier (Stacking).
    For this heuristic baseline:
      - Imaging is considered the strongest diagnostic evidence (weight 0.45)
      - Clinical Notes contain direct symptoms (weight 0.35)
      - Wearables provide early physiological warning (weight 0.20)
    """
    weights = {
        'wearable': 0.20,
        'imaging': 0.45,
        'notes': 0.35
    }
    
    active_scores = {}
    if wearable_prob is not None:
        active_scores['wearable'] = wearable_prob
    if imaging_prob is not None:
        active_scores['imaging'] = imaging_prob
    if notes_prob is not None:
        active_scores['notes'] = notes_prob
        
    if not active_scores:
        return {"fused_score": 0.0, "active_modalities": []}
        
    # Re-normalize weights based on available modalities
    total_active_weight = sum([weights[k] for k in active_scores.keys()])
    
    fused_score = 0.0
    for key, prob in active_scores.items():
        normalized_weight = weights[key] / total_active_weight
        fused_score += prob * normalized_weight
        
    # Determine risk level
    if fused_score > 0.75:
        level = "Critical"
    elif fused_score > 0.50:
        level = "High"
    elif fused_score > 0.25:
        level = "Moderate"
    else:
        level = "Low"
        
    return {
        "fused_score": float(fused_score),
        "risk_level": level,
        "active_modalities": list(active_scores.keys())
    }
