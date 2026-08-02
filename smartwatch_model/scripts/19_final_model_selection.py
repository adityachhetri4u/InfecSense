"""
Phase 18: Final Model Selection
================================
Retrains the finalized XGBoost model on the entire dataset (100% of data),
and saves the serialized model, feature names, and metadata for deployment.

Run: python -m scripts.19_final_model_selection
"""

import os
import sys
import warnings
import json
import joblib
import pandas as pd
from xgboost import XGBClassifier
from datetime import datetime

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, ensure_dirs, 
                        DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def main():
    phase_header(18, "Final Model Selection & Saving")
    ensure_dirs()
    
    # Load dataset
    path = os.path.join(DATA_PROCESSED, "data_final_labeled.csv")
    if not os.path.exists(path):
        print(f"  ⚠ Error: {path} not found.")
        return
        
    df = pd.read_csv(path)
    
    target = 'Final_Target_Label'
    all_features = get_feature_columns(df, include_engineered=True)
    exclude = ['Rule_Risk_Score', 'Rule_Binary_Label', 'Rule_HR_Flag',
               'Rule_SpO2_Flag', 'Rule_Sleep_Flag', 'Rule_Steps_Flag',
               'Rule_Stress_Flag', 'Combined_Flag_Score', 
               'Hybrid_Union_Label', 'Hybrid_Intersection_Label',
               'Final_Target_Label']
    exclude += [c for c in df.columns if c.startswith('Unsupervised_')]
    
    features = [c for c in all_features if c not in exclude]
    df_valid = df.dropna(subset=features + [target])
    
    X = df_valid[features].values
    y = df_valid[target].values
    
    print(f"  Training on ALL {len(y):,} available instances to maximize learning...")
    
    # Load Best Params
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
        print(f"  Loaded hyperparameter configuration from Phase 9.")
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    final_model = XGBClassifier(**best_params, random_state=42)
    final_model.fit(X, y)
    
    # Save Model
    model_path = os.path.join(MODELS_DIR, "final_xgboost_model.joblib")
    joblib.dump(final_model, model_path)
    print(f"\n  → Serialized final model saved to: {model_path}")
    
    # Save Metadata
    metadata = {
        'model_type': 'XGBClassifier',
        'train_date': datetime.now().isoformat(),
        'n_features': len(features),
        'features': features,
        'hyperparameters': best_params,
        'training_samples': len(y)
    }
    
    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"  → Model metadata saved to: {meta_path}")
    
    phase_complete(18, "Final Model Selection & Saving")


if __name__ == "__main__":
    main()
