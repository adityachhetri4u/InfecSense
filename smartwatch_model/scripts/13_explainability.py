"""
Phase 12: Explainability
=========================
Uses SHAP (SHapley Additive exPlanations) and LIME to interpret 
the final tuned XGBoost model and identify key physiological drivers of risk.

Run: python -m scripts.13_explainability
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
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns
from src.explainability import run_shap_analysis, plot_shap_summary, plot_shap_bar, get_lime_explainer


def main():
    phase_header(12, "Explainability (SHAP & LIME)")
    ensure_dirs()
    
    # Load dataset with final labels
    path = os.path.join(DATA_PROCESSED, "data_final_labeled.csv")
    if not os.path.exists(path):
        print(f"  ⚠ Error: {path} not found. Run Phase 8 first.")
        return
        
    df = pd.read_csv(path)
    print(f"  Loaded dataset: {df.shape[0]:,} rows\n")
    
    # Target and Features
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
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train Tuned XGBoost
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'max_depth' in best_params: best_params['max_depth'] = int(best_params['max_depth'])
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    print("  Training final tuned XGBoost...")
    model = XGBClassifier(**best_params, random_state=42)
    model.fit(X_train, y_train)
    
    # ---- SHAP Analysis ----
    print("\n  Running SHAP analysis (Global Explainability)...")
    
    # Use a sample for SHAP if dataset is large, but 10k is fine for TreeExplainer
    X_shap = X_test
    
    explainer, shap_values = run_shap_analysis(model, X_shap, features)
    
    print("  Generating SHAP Summary (Beeswarm) Plot...")
    fig_summary = plot_shap_summary(shap_values, X_shap, features)
    save_figure(fig_summary, 'shap_summary.png', 'explainability')
    plt.close(fig_summary)
    
    print("  Generating SHAP Feature Importance (Bar) Plot...")
    fig_bar = plot_shap_bar(shap_values, X_shap, features)
    save_figure(fig_bar, 'shap_importance.png', 'explainability')
    plt.close(fig_bar)
    
    # SHAP Interaction (Top 2 features)
    print("  Generating SHAP Dependence Plot for Top Feature...")
    # Calculate mean absolute SHAP values to find top features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_feature_idx = np.argsort(mean_abs_shap)[-1]
    top_feature_name = features[top_feature_idx]
    
    fig_dep = plt.figure(figsize=(10, 6))
    import shap
    shap.dependence_plot(top_feature_idx, shap_values, X_shap, feature_names=features, show=False)
    plt.tight_layout()
    save_figure(fig_dep, f'shap_dependence_{top_feature_name}.png', 'explainability')
    plt.close(fig_dep)
    
    # ---- LIME Analysis ----
    print("\n  Running LIME analysis (Local Explainability)...")
    lime_explainer = get_lime_explainer(X_train, features)
    
    # Pick one True Positive and one True Negative
    y_pred = model.predict(X_test)
    
    tp_idx = np.where((y_test == 1) & (y_pred == 1))[0]
    tn_idx = np.where((y_test == 0) & (y_pred == 0))[0]
    
    if len(tp_idx) > 0:
        idx = tp_idx[0]
        print(f"  Explaining True Positive (High Risk) at index {idx}...")
        exp = lime_explainer.explain_instance(X_test[idx], model.predict_proba, num_features=5)
        fig_lime_tp = exp.as_pyplot_figure()
        plt.tight_layout()
        save_figure(fig_lime_tp, 'lime_true_positive.png', 'explainability')
        plt.close(fig_lime_tp)
        
    if len(tn_idx) > 0:
        idx = tn_idx[0]
        print(f"  Explaining True Negative (Normal) at index {idx}...")
        exp = lime_explainer.explain_instance(X_test[idx], model.predict_proba, num_features=5)
        fig_lime_tn = exp.as_pyplot_figure()
        plt.tight_layout()
        save_figure(fig_lime_tn, 'lime_true_negative.png', 'explainability')
        plt.close(fig_lime_tn)
    
    phase_complete(12, "Explainability (SHAP & LIME)")


if __name__ == "__main__":
    main()
