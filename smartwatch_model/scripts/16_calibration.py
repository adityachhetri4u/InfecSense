"""
Phase 15: Model Calibration
============================
Evaluates how well the predicted probabilities of the model match the
actual empirical probabilities of the risk classes.

Run: python -m scripts.16_calibration
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def main():
    phase_header(15, "Model Calibration")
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
    
    # Train-val-test split for calibration
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    ) # 0.25 x 0.8 = 0.2
    
    # Load Best Params
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    print("  Training Uncalibrated XGBoost model...")
    model_uncalibrated = XGBClassifier(**best_params, random_state=42)
    model_uncalibrated.fit(X_train, y_train)
    
    prob_uncalibrated = model_uncalibrated.predict_proba(X_test)[:, 1]
    
    print("  Training Calibrated XGBoost model (Isotonic Regression)...")
    # Instead of 'prefit', we use cross-validation over the train set
    model_calibrated = CalibratedClassifierCV(estimator=model_uncalibrated, method='isotonic', cv=3)
    model_calibrated.fit(X_train_val, y_train_val)
    
    prob_calibrated = model_calibrated.predict_proba(X_test)[:, 1]
    
    # Evaluate Calibration
    brier_uncal = brier_score_loss(y_test, prob_uncalibrated)
    brier_cal = brier_score_loss(y_test, prob_calibrated)
    
    ll_uncal = log_loss(y_test, prob_uncalibrated)
    ll_cal = log_loss(y_test, prob_calibrated)
    
    print("\n  Calibration Metrics:")
    print(f"    Uncalibrated Brier Score: {brier_uncal:.4f} (Log Loss: {ll_uncal:.4f})")
    print(f"    Calibrated Brier Score:   {brier_cal:.4f} (Log Loss: {ll_cal:.4f})")
    
    if brier_cal < brier_uncal:
        print("    -> Calibration improved probability estimates.")
    else:
        print("    -> XGBoost was already well-calibrated; isotonic regression slightly degraded or didn't improve.")
    
    # Plot Calibration Curves
    print("\n  Generating Calibration Plot...")
    fig, ax = plt.subplots(figsize=(10, 8))
    
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob_uncalibrated, n_bins=10)
    ax.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"Uncalibrated (Brier={brier_uncal:.3f})")
    
    fraction_of_positives_cal, mean_predicted_value_cal = calibration_curve(y_test, prob_calibrated, n_bins=10)
    ax.plot(mean_predicted_value_cal, fraction_of_positives_cal, "o-", label=f"Isotonic Calibrated (Brier={brier_cal:.3f})")
    
    ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    ax.set_ylabel("Fraction of Positives")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_title("Calibration Curve (Reliability Diagram)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    save_figure(fig, 'calibration_curve.png', 'calibration')
    plt.close(fig)
    
    phase_complete(15, "Model Calibration")


if __name__ == "__main__":
    main()
