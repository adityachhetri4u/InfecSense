"""
Phase 17: Model Complexity
===========================
Analyzes the tradeoff between model complexity (e.g., max_depth) and
generalization performance (F1 Score) to ensure the model isn't overfitting.

Run: python -m scripts.18_model_complexity
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import (phase_header, phase_complete, save_figure, 
                        ensure_dirs, DATA_PROCESSED, MODELS_DIR)
from src.feature_engineering import get_feature_columns


def main():
    phase_header(17, "Model Complexity Analysis")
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
    
    # Load Best Params
    params_path = os.path.join(MODELS_DIR, "best_xgb_params.csv")
    if os.path.exists(params_path):
        best_params = pd.read_csv(params_path).iloc[0].to_dict()
    else:
        best_params = {'n_estimators': 200, 'learning_rate': 0.05, 'use_label_encoder': False}
    
    if 'n_estimators' in best_params: best_params['n_estimators'] = int(best_params['n_estimators'])
    if 'min_child_weight' in best_params: best_params['min_child_weight'] = int(best_params['min_child_weight'])
    
    # Analyze max_depth
    depths = range(1, 13)
    train_scores = []
    val_scores = []
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("  Evaluating Model Complexity (max_depth) vs F1 Score...")
    
    for depth in tqdm(depths, desc="  Tree Depths"):
        current_params = best_params.copy()
        current_params['max_depth'] = depth
        
        t_scores = []
        v_scores = []
        
        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            model = XGBClassifier(**current_params, random_state=42)
            model.fit(X_train, y_train)
            
            t_scores.append(f1_score(y_train, model.predict(X_train), zero_division=0))
            v_scores.append(f1_score(y_val, model.predict(X_val), zero_division=0))
            
        train_scores.append(np.mean(t_scores))
        val_scores.append(np.mean(v_scores))
        
    print("\n  Generating Complexity Curve...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(depths, train_scores, 'o-', color='blue', label='Training F1 Score')
    ax.plot(depths, val_scores, 'o-', color='green', label='Validation F1 Score')
    
    # Mark the chosen best parameter
    optimal_depth = best_params.get('max_depth', 5)
    if optimal_depth in depths:
        idx = list(depths).index(optimal_depth)
        ax.axvline(x=optimal_depth, color='red', linestyle='--', label=f'Selected Depth ({optimal_depth})')
        ax.plot(optimal_depth, val_scores[idx], 'r*', markersize=15)
        
    ax.set_title('Model Complexity vs Generalization (Bias-Variance Tradeoff)')
    ax.set_xlabel('Maximum Tree Depth (max_depth)')
    ax.set_ylabel('F1 Score')
    ax.set_xticks(depths)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    save_figure(fig, 'complexity_curve.png', 'model_comparison')
    plt.close(fig)
    
    phase_complete(17, "Model Complexity")


if __name__ == "__main__":
    main()
